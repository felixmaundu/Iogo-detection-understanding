#!/usr/bin/env python3
"""
Main entry point for Logo Recognition with Continuous Learning.

Usage examples:
  # Train/setup model
  python main.py --train

  # Predict a single image
  python main.py --predict --image_path ./logos/test.jpg

  # Predict + update model with corrected label
  python main.py --predict --image_path ./logos/test.jpg --correct_label "MyBrand"
"""
import argparse
import os
import sys

from src.utils import load_config, setup_logger
from src.recognizer import LogoRecognizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Logo Recognition with Continuous Learning"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to YAML config file"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train command
    train_parser = subparsers.add_parser("train", help="Train/retrain the KNN model")
    train_parser.add_argument(
        "--data_dir", type=str,
        help="Override data directory for training"
    )

    # Predict command
    pred_parser = subparsers.add_parser("predict", help="Predict and optionally update on a single image")
    pred_parser.add_argument(
        "--image_path", type=str, required=True,
        help="Path to image to classify"
    )
    pred_parser.add_argument(
        "--correct_label", type=str,
        help="If provided, treat as ground truth and update model"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Load config
    cfg = load_config(args.config)

    # Prepare logging
    os.makedirs(os.path.dirname(cfg["run_log"]), exist_ok=True)
    logger = setup_logger(cfg["run_log"])
    logger.info("Starting Logo Recognition CLI")

    # Initialize recognizer
    recog = LogoRecognizer(
        device="cpu",
        k=cfg.get("k_neighbors", 3),
        img_size=cfg.get("img_size", 224)
    )

    # Handle commands
    if args.command == "train":
        data_dir = args.data_dir or cfg["data_dir"]
        logger.info(f"Training model on data dir: {data_dir}")
        recog.fit(data_dir, batch_size=cfg.get("batch_size", 16))
        # Save checkpoint
        os.makedirs(os.path.dirname(cfg["checkpoint_path"]), exist_ok=True)
        recog.save(cfg["checkpoint_path"])
        logger.info(f"Model checkpoint saved to {cfg['checkpoint_path']}")

    elif args.command == "predict":
        # Load existing model
        if os.path.exists(cfg["checkpoint_path"]):
            recog.load(cfg["checkpoint_path"])
            logger.info(f"Loaded checkpoint from {cfg['checkpoint_path']}")
        else:
            logger.warning("No checkpoint found; running fit first.")
            recog.fit(cfg["data_dir"], batch_size=cfg.get("batch_size", 16))

        # Prediction
        logger.info(f"Predicting image: {args.image_path}")
        pred = recog.predict(args.image_path)
        print(f"Prediction: {pred}")

        # Optional continuous learning update
        if args.correct_label:
            logger.info(f"Updating model with corrected label: {args.correct_label}")
            recog.update(args.image_path, args.correct_label)
            recog.save(cfg["checkpoint_path"])
            logger.info("Updated model saved after correction.")
            new_pred = recog.predict(args.image_path)
            print(f"New prediction after update: {new_pred}")

    else:
        logger.error(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
