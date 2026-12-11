import os
import shutil
import sys
from typing import Any

import torch
import torch._dynamo
from transformers import (
    EarlyStoppingCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from homr.simple_logging import eprint
from homr.transformer.configs import Config
from training.architecture.transformer.tromr_arch import TrOMR, load_model
from training.omr_datasets.convert_grandstaff import (
    convert_grandstaff,
    grandstaff_train_index,
)
from training.omr_datasets.convert_lieder import convert_lieder, lieder_train_index
from training.omr_datasets.convert_primus import (
    convert_primus_dataset,
    primus_train_index,
)
from training.run_id import get_run_id
from training.transformer.data_loader import label_names, load_dataset
from training.transformer.distribute import Distribute
from training.transformer.metrics import HomrTrainer
from training.transformer.mix_datasets import mix_training_sets

torch._dynamo.config.suppress_errors = True


class FreezeCallback(TrainerCallback):
    """
    Callback to freeze the backbone for a set number of epochs.
    Standard practice is ~2 epochs.
    """

    def __init__(self, epochs_to_freeze: int = 2):
        self.epochs_to_freeze = epochs_to_freeze
        self._backbone_frozen = False

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        model = kwargs.get("model")
        if model and hasattr(model, "freeze_backbone"):
            eprint(f"Freezing backbone for the first {self.epochs_to_freeze} epochs")
            model.freeze_backbone()
            self._backbone_frozen = True

    def on_epoch_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        model = kwargs.get("model")
        if model and self._backbone_frozen and state.epoch and state.epoch >= self.epochs_to_freeze:
            eprint(f"Unfreezing backbone at epoch {state.epoch}")
            model.unfreeze_backbone()
            self._backbone_frozen = False


def load_training_index(file_path: str) -> list[str]:
    with open(file_path) as f:
        return f.readlines()


def check_data_source(all_file_paths: list[str]) -> bool:
    result = True
    for file_paths in all_file_paths:
        paths = file_paths.strip().split(",")
        for path in paths:
            if path == "nosymbols":
                continue
            if not os.path.exists(path):
                eprint(f"Index {file_paths} does not exist due to {path}")
                result = False
    return result


def load_and_mix_training_sets(
    index_paths: list[str], weights: list[float], number_of_files: int
) -> list[str]:
    if len(index_paths) != len(weights):
        eprint("Error: Number of index paths and weights do not match")
        sys.exit(1)
    data_sources = [load_training_index(index) for index in index_paths]
    if not all(check_data_source(data) for data in data_sources):
        eprint("Error in datasets found")
        sys.exit(1)
    eprint(
        "Total number of training files to choose from", sum([len(data) for data in data_sources])
    )
    return mix_training_sets(data_sources, weights, number_of_files)


script_location = os.path.dirname(os.path.realpath(__file__))

git_root = os.path.join(script_location, "..", "..")


def _check_datasets_are_present(selected_datasets: list[str]) -> list[str]:
    for dataset in selected_datasets:
        if dataset == primus_train_index and not os.path.exists(primus_train_index):
            convert_primus_dataset()

        if dataset == grandstaff_train_index and not os.path.exists(grandstaff_train_index):
            convert_grandstaff()

        if dataset == lieder_train_index and not os.path.exists(lieder_train_index):
            convert_lieder()
    return selected_datasets


def train_transformer(
    fp32: bool = False, resume: str = "", smoke_test: bool = False, fine_tune: bool = False
) -> None:
    distribute = Distribute()

    number_of_epochs = 35
    if smoke_test:
        number_of_epochs = 10
    elif fine_tune:
        number_of_epochs = 15
    resume_from_checkpoint = None

    checkpoint_folder = "current_training"
    if resume:
        resume_from_checkpoint = os.path.join(git_root, checkpoint_folder, resume)
    elif os.path.exists(os.path.join(git_root, checkpoint_folder)):
        if distribute.is_rank0():
            shutil.rmtree(os.path.join(git_root, checkpoint_folder))

    dataset_index = [lieder_train_index, grandstaff_train_index, primus_train_index]
    if distribute.is_rank0():
        _check_datasets_are_present(dataset_index)
    distribute.barrier()

    if smoke_test:
        number_of_files = -1
        train_index = load_and_mix_training_sets(
            dataset_index,
            [1.0, 1.0, 1.0],
            number_of_files,
        )
    else:
        number_of_files = -1
        train_index = load_and_mix_training_sets(
            dataset_index,
            [1.0, 1.0, 1.0],
            number_of_files,
        )

    config = Config()
    datasets = load_dataset(train_index, config, val_split=0.1)

    compile_threshold = 50000
    compile_model = (
        number_of_files < 0 or number_of_files * number_of_epochs >= compile_threshold
    )  # Compiling needs time, but pays off for large datasets
    if compile_model:
        eprint("Compiling model")

    run_id = get_run_id()

    batch_size = 8  # 8gb vram

    train_args = TrainingArguments(
        checkpoint_folder,
        torch_compile=compile_model,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-5 if fine_tune else 1e-4,
        optim="adamw_torch_fused",
        gradient_accumulation_steps=max(1, 4 // distribute.get_world_size()),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size // 2,
        num_train_epochs=number_of_epochs,
        weight_decay=0.05,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=["tensorboard"],
        logging_dir=os.path.join("logs", f"run{run_id}"),
        label_names=label_names,
        bf16=not fp32,
        dataloader_pin_memory=True,
        dataloader_num_workers=12,
    )

    if fine_tune:
        eprint("Fine tuning model from", config.filepaths.checkpoint)
        model = load_model(config)
        model.freeze_encoder()
        model.freeze_decoder()
        model.unfreeze_lift_decoder()
    else:
        model = TrOMR(config)

    model_name = "pytorch_model"

    model_destination = os.path.join(
        git_root, "training", "architecture", "transformer", f"{model_name}_{run_id}.pth"
    )

    if os.path.exists(model_destination):
        eprint("Model already exists", model_destination)
        distribute.destroy()
        return

    try:
        callbacks: list[TrainerCallback] = [EarlyStoppingCallback(early_stopping_patience=5)]
        if not fine_tune:
            callbacks.append(FreezeCallback(epochs_to_freeze=2))

        trainer = HomrTrainer(
            model,
            train_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["validation"],
            callbacks=callbacks,
            distribute=distribute,
        )

        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    except KeyboardInterrupt:
        eprint("Interrupted")
    if distribute.is_rank0():
        torch.save(model.state_dict(), model_destination)
        eprint(f"Saved model to {model_destination}")
    distribute.barrier()
    distribute.destroy()


def train_arabic(  # noqa: PLR0913
    train_index: str,
    validation_index: str,
    output_dir: str,
    epochs: int = 30,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    patience: int = 10,
) -> None:
    """Fine-tune on our own small dataset (Arabic half-flats / half-sharps).

    Differences from --fine: our own train and validation lists are used as given (no random 10%
    split, so the split by book piece is kept; the test list is never loaded here), and every
    output goes to output_dir, so the original checkpoint is never overwritten. As in --fine, the
    encoder and decoder are frozen and only the accidental (lift) layers learn. The checkpoint with
    the best validation accuracy is kept (load_best_model_at_end).
    """
    import json  # noqa: PLC0415

    os.makedirs(output_dir, exist_ok=False)  # never overwrite an earlier experiment
    train_list = load_training_index(train_index)
    validation_list = load_training_index(validation_index)
    if not check_data_source(train_list) or not check_data_source(validation_list):
        eprint("Error in datasets found")
        sys.exit(1)
    config = Config()
    datasets = {
        "train": load_dataset(train_list, config)["train"],
        "validation": load_dataset(validation_list, config, val_split=1.0)["validation"],
    }
    settings = {
        "checkpoint": config.filepaths.checkpoint,
        "lift_vocab": config.lift_vocab,
        "train_index": os.path.abspath(train_index),
        "validation_index": os.path.abspath(validation_index),
        "train_samples": len(train_list),
        "validation_samples": len(validation_list),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "early_stopping_patience": patience,
        "trainable": "lift layers" + (" + rhythm embedding/output (key signatures)" if os.environ.get('HOMR_MICROTONAL_KEYS') == '1' else ''),
        "microtonal_keys": os.environ.get('HOMR_MICROTONAL_KEYS') == '1',
        "rhythm_vocab": config.vocab.rhythm,
    }
    with open(os.path.join(output_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)

    model = load_model(config)
    model.freeze_encoder()
    model.freeze_decoder()
    model.unfreeze_lift_decoder()

    if os.environ.get('HOMR_MICROTONAL_KEYS') == '1':
        model.unfreeze_key_decoder()

    train_args = TrainingArguments(
        os.path.join(output_dir, "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.0,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        report_to=["tensorboard"],
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=1,
        label_names=label_names,
        bf16=True,
        dataloader_num_workers=4,
    )
    trainer = HomrTrainer(
        model,
        train_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
        distribute=Distribute(),
    )
    trainer.train()
    with open(os.path.join(output_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    destination = os.path.join(output_dir, "best_model.pth")
    torch.save(model.state_dict(), destination)
    eprint(f"Best model (by validation accuracy) saved to {destination}")


if __name__ == "__main__":
    if "--arabic" in sys.argv:
        # train.py --arabic TRAIN.txt VALIDATION.txt OUTPUT_DIR [EPOCHS] [LEARNING_RATE]
        i = sys.argv.index("--arabic")
        extra = sys.argv[i + 4 :]
        train_arabic(
            sys.argv[i + 1],
            sys.argv[i + 2],
            sys.argv[i + 3],
            epochs=int(extra[0]) if extra else 30,
            learning_rate=float(extra[1]) if len(extra) > 1 else 1e-4,
        )
    elif "--fine" in sys.argv:
        train_transformer(fp32=False, fine_tune=True)
    elif len(sys.argv) > 1:
        raise ValueError("Unknown argument")
    else:
        train_transformer(smoke_test=True)
