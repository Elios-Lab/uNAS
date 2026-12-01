import logging
from typing import Optional

import keras
import tensorflow as tf
import tensorflow_model_optimization as tfmot

from uNAS.config import TrainingConfig
from uNAS.pruning import DPFPruning
from uNAS.utils import debug_mode

class ModelTrainer:
    """Trains Keras models according to the specified config."""
    def __init__(self, training_config: TrainingConfig):
        self.log = logging.getLogger("Model trainer")
        self.config = training_config
        self.distillation = training_config.distillation
        self.pruning = training_config.pruning
        self.dataset = training_config.dataset

    def train_and_eval(self, model: tf.keras.Model,
                       epochs: Optional[int] = None, sparsity: Optional[float] = None):
        """
        Trains a Keras model and returns its validation set error (1.0 - accuracy).
        """
        if not self.config.serialized_dataset:
            dataset = self.config.dataset
        else:
            # Dynamically load datasets
            dataset = self.config.dataset()
        batch_size = self.config.batch_size
        sparsity = sparsity or 0.0

        train = dataset.train_dataset() \
            .shuffle(batch_size * 8) \
            .batch(batch_size)\
            .prefetch(tf.data.AUTOTUNE)

        val = dataset.validation_dataset() \
            .batch(batch_size)\
            .prefetch(tf.data.experimental.AUTOTUNE)
        
        # TODO: check if this works, make sure we're excluding the last layer from the student
        if self.pruning and self.distillation:
            raise NotImplementedError()

        if self.config.use_qat and self.pruning:
            raise NotImplementedError("QAT and pruning cannot be used simultaneously.")

        if self.distillation:
            teacher = tf.keras.models.load_model(self.distillation.distill_from)
            teacher._name = "teacher_"
            teacher.trainable = False

            t, a = self.distillation.temperature, self.distillation.alpha

            # Assemble a parallel model with the teacher and student
            i = tf.keras.Input(shape=dataset.input_shape)
            cxent = tf.keras.losses.CategoricalCrossentropy()

            stud_logits = model(i)
            tchr_logits = teacher(i)

            o_stud = tf.keras.layers.Softmax()(stud_logits / t)
            o_tchr = tf.keras.layers.Softmax()(tchr_logits / t)
            teaching_loss = (a * t * t) * cxent(o_tchr, o_stud)

            model = tf.keras.Model(inputs=i, outputs=stud_logits)
            model.add_loss(teaching_loss, inputs=True)

        # Wrap with fake-quantization nodes when QAT is requested.
        # This must happen after the distillation wrapper (if any) is assembled
        # and before the model is compiled, so that the QAT ops are part of the
        # graph that is optimised.
        if self.config.use_qat:
            model = tfmot.quantization.keras.quantize_model(model)

        # Loss and metric come from the Keras package the model was built with. Importing
        # tensorflow_model_optimization can turn tf.keras into the legacy Keras 2 package in the
        # Ray workers, while the search spaces build Keras 3 models; a Keras 3 model never resets
        # a Keras 2 metric, so the validation accuracy (or MAE) would accumulate over the whole run.
        K = keras if type(model).__module__.split(".")[0] == "keras" else tf.keras
        if dataset.num_classes < 2:#Regression
            loss = K.losses.MeanAbsoluteError()
            metric = K.metrics.MeanAbsoluteError(name="mae")
        else:
            if dataset.num_classes == 2:
                loss = K.losses.BinaryCrossentropy(from_logits=True)
                metric = K.metrics.BinaryAccuracy(name="accuracy")
            else:
                loss = K.losses.SparseCategoricalCrossentropy(from_logits=True)
                metric = K.metrics.SparseCategoricalAccuracy(name="accuracy")
        model.compile(optimizer=self.config.optimizer,
                      loss=loss, metrics=[metric])

        class_weight = {k: v for k, v in enumerate(dataset.class_weight())} \
            if self.config.use_class_weight else None
        epochs = epochs or self.config.epochs
        callbacks = self.config.callbacks()
        check_logs_from_epoch = 0

        pruning_cb = None
        if self.pruning and sparsity > 0.0:
            assert 0.0 < sparsity <= 1.0
            self.log.info(f"Target sparsity: {sparsity:.4f}")
            pruning_cb = DPFPruning(target_sparsity=sparsity, structured=self.pruning.structured,
                                    start_pruning_at_epoch=self.pruning.start_pruning_at_epoch,
                                    finish_pruning_by_epoch=self.pruning.finish_pruning_by_epoch)
            check_logs_from_epoch = self.pruning.finish_pruning_by_epoch
            callbacks.append(pruning_cb)

        log = model.fit(train, epochs=epochs, validation_data=val,
                        verbose=1 if debug_mode() else 2,
                        callbacks=callbacks, class_weight=class_weight)

        test = dataset.test_dataset() \
            .batch(batch_size)\
            .prefetch(tf.data.experimental.AUTOTUNE)
        _, test_acc = model.evaluate(test, verbose=0)

        if(dataset.num_classes>=2):
            val_error = 1.0 - log.history["val_accuracy"][-1] if self.pruning and self.pruning.finish_pruning_by_epoch >= epochs else 1.0 - max(log.history["val_accuracy"][check_logs_from_epoch:])
        else:
            val_error = log.history["val_mae"][-1] if self.pruning and self.pruning.finish_pruning_by_epoch >= epochs else min(log.history["val_mae"][check_logs_from_epoch:])
            
        return {
            "val_error": val_error,
            "test_error": 1.0 - test_acc if dataset.num_classes>=2 else test_acc, # classification 1 - test, regression test
            "pruned_weights": pruning_cb.weights if pruning_cb else None
        }

    def __reduce__(self):
        """
        Exclude unpicklable attributes (like datasets) during serialization.
        """
        state = self.__dict__.copy()
        state.pop("dataset", None)  # Exclude the dataset class
        return (self.__class__, (self.config,), state)