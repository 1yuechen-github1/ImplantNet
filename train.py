import os
import argparse

from dataset import get_implant_dataset, get_implant_dataset_pt, get_region_dataset, preprocess_to_pt
from engine import Engine
from models.factory import MODEL_NAMES, build_model


def get_args_parser():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--val_every', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--dataset_dir', type=str, default='./ImplantData/datasets/ImplantGeneration/2_UP')
    parser.add_argument('--task', type=str, default='ImplantGeneration_UNet_2_UP')
    parser.add_argument('--model', type=str, choices=MODEL_NAMES, default='unet')
    parser.add_argument('--pt_dir', type=str, default=None,
                        help='Directory of preprocessed .pt cases; enables fast tensor loading')
    parser.add_argument('--split_json', type=str, default=None,
                        help='Optional JSON with train/val case IDs (used by k-fold training)')
    parser.add_argument('--preprocess_pt', action='store_true',
                        help='Convert NIfTI cases to .pt files, then exit')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Windows + RAM-resident PT cache: keep at 0 to avoid worker dataset copies')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint path to resume, e.g. results_dir/task/weight/last.pt')
    parser.add_argument('--in_channels', type=int, default=None,
                        help='Number of input channels; default: auto-detect from the data')


    return parser


def main(args) :

    if args.preprocess_pt:
        pt_dir = args.pt_dir or os.path.join(args.dataset_dir, "pt_cache")
        preprocess_to_pt(args.dataset_dir, pt_dir)
        print(f"Preprocessed tensors saved in: {pt_dir}")
        return

    if args.pt_dir:
        train_ds, val_ds = get_implant_dataset_pt(
            data_dir=args.dataset_dir, pt_dir=args.pt_dir, split_json=args.split_json
        )
    else:
        train_ds, val_ds = get_implant_dataset(
            data_dir=args.dataset_dir, split_json=args.split_json
        )

    if args.in_channels is None:
        args.in_channels = train_ds.num_channels
    elif args.in_channels != train_ds.num_channels:
        raise ValueError(
            f"--in_channels={args.in_channels} but dataset has "
            f"{train_ds.num_channels} channel(s)"
        )
    if getattr(val_ds, "num_channels", args.in_channels) != args.in_channels:
        raise ValueError(
            f"train has {args.in_channels} channel(s) but val has "
            f"{val_ds.num_channels}"
        )
    print(f"Using {args.in_channels} input channel(s)")

    model = build_model(args.model, in_channels=args.in_channels)

    
    engine = Engine(
        model = model,
        max_epochs = args.num_epochs,
        batch_size = args.batch_size,
        val_every = args.val_every,
        num_workers = args.num_workers,
        amp = True,
        results_dir = args.results_dir
    )

    if args.resume:
        engine.load_state_dict(args.resume)
    
    engine.train(train_dataset=train_ds, val_dataset=val_ds)


if __name__ == "__main__" :
    
    parser = argparse.ArgumentParser('', parents=[get_args_parser()])
    args = parser.parse_args()
    
    args.results_dir = os.path.join(args.results_dir, args.task)
    os.makedirs(args.results_dir, exist_ok=True)
    
    main(args)
