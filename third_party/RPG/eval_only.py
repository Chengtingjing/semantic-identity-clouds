# Copyright (c) Meta Platforms, Inc. and affiliates.
# Local evaluation helper for checkpoint-only experiments.

import argparse
import os

from genrec.utils import (
    get_config,
    init_seed,
    init_logger,
    init_device,
    get_dataset,
    get_tokenizer,
    get_model,
    get_trainer,
    parse_command_line_args,
)

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='RPG', help='Model name')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint path')
    return parser.parse_known_args()


if __name__ == '__main__':
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)
    config = get_config(
        model_name=args.model,
        dataset_name=args.dataset,
        config_file=None,
        config_dict=command_line_configs,
    )
    config['device'], config['use_ddp'] = init_device()
    project_dir = os.path.join(
        config['tensorboard_log_dir'],
        config['dataset'],
        config['model'],
    )
    config['accelerator'] = Accelerator(log_with='tensorboard', project_dir=project_dir)

    init_seed(config['rand_seed'], config['reproducibility'])
    init_logger(config)
    logger = config['accelerator'].print
    logger(f'Device: {config["device"]}')

    raw_dataset = get_dataset(args.dataset)(config)
    split_datasets = raw_dataset.split()
    tokenizer = get_tokenizer(args.model)(config, raw_dataset)
    tokenized_test = tokenizer.tokenize({'test': split_datasets['test']})['test']

    model = get_model(args.model)(config, raw_dataset, tokenizer)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config['device']))

    trainer = get_trainer(args.model)(config, model, tokenizer)
    test_dataloader = DataLoader(
        tokenized_test,
        batch_size=config['eval_batch_size'],
        shuffle=False,
        collate_fn=tokenizer.collate_fn['test'],
    )

    model, test_dataloader = config['accelerator'].prepare(model, test_dataloader)
    trainer.model = model
    trainer.model.generate_w_decoding_graph = True
    test_results = trainer.evaluate(test_dataloader)
    logger(f'Test Results: {test_results}')
    trainer.end()
