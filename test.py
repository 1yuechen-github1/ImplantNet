import os
import argparse

from dataset import get_implant_dataset, get_implant_dataset_pt
from engine import Engine
from models.factory import MODEL_NAMES, build_model


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./ImplantData/datasets/ImplantGeneration/2_UP')
    parser.add_argument('--task', type=str, default='ImplantGeneration_UNet_2_UP')
    parser.add_argument('--model', choices=MODEL_NAMES, default='unet')
    parser.add_argument('--pt_dir', type=str, default=None)
    parser.add_argument('--split_json', type=str, default=None,
                        help='Export validation cases from this fold JSON')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path; defaults to results_dir/task/weight/best.pt')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--in_channels', type=int, default=None,
                        help='Number of input channels; default: auto-detect from the data')

    return parser


def main(args) :
    
    # Use the original NIfTI files so the exported mask can retain their
    # spatial metadata (origin, spacing, and direction).
    test_ds = get_implant_dataset(data_dir=args.dataset_dir, is_train=False,
                                  split_json=args.split_json)
    
    if args.in_channels is None:
        args.in_channels = test_ds.num_channels
    elif args.in_channels != test_ds.num_channels:
        raise ValueError(
            f"--in_channels={args.in_channels} but dataset has "
            f"{test_ds.num_channels} channel(s)"
        )
    print(f"Using {args.in_channels} input channel(s)")

    model = build_model(args.model, in_channels=args.in_channels)
    
    engine = Engine(
        model = model,
        results_dir = args.results_dir,
        num_workers = args.num_workers,
    )

    engine.load_state_dict(args.checkpoint or os.path.join(args.results_dir, "weight", "best.pt"))
    engine.inference(test_dataset=test_ds)


if __name__ == "__main__" :
    
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    
    args.results_dir = os.path.join(args.results_dir, args.task)
    os.makedirs(args.results_dir, exist_ok=True)
    
    main(args)
