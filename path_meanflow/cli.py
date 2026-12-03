"""Command-line entry points for forest training, Studio and vehicle export."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m path_meanflow", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for stage in ("stage1", "stage2"):
        command = commands.add_parser(f"train-{stage}", help=f"train {stage} from a YAML recipe")
        command.add_argument("--config", required=True)
        command.add_argument("--output")
        command.add_argument("--max-contexts", type=int)
        command.add_argument("--epochs", type=int)
        command.add_argument("--batch-size", type=int)
        command.add_argument("--device")
        if stage == "stage2":
            command.add_argument("--max-updates", type=int)
            command.add_argument("--prior-checkpoint")
            command.add_argument("--resume-checkpoint", help="Continue the latest snapshot in the same Stage 2 run")
            command.add_argument("--validation-contexts", type=int)
            command.add_argument("--validation-sources", type=int)

    studio = commands.add_parser("studio", help="serve the interactive web studio")
    studio.add_argument("--host", default="0.0.0.0")
    studio.add_argument("--port", type=int, default=8788)
    studio.add_argument("--device", default="cuda")
    bundle = commands.add_parser("export-bundle", help="export a vehicle inference bundle")
    bundle.add_argument("--checkpoint", required=True)
    bundle.add_argument("--output", required=True)
    bundle.add_argument("--archive", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "studio":
        from apps.studio.server import main as serve

        serve(["--host", args.host, "--port", str(args.port), "--device", args.device])
    elif args.command == "export-bundle":
        from deployment.export_bundle import export

        export(args.checkpoint, args.output, archive=args.archive)
    else:
        import torch

        from .training.config import load_training_config

        stage = args.command.removeprefix("train-")
        overrides = {name: value for name, value in vars(args).items()
                     if name not in ("command", "config", "resume_checkpoint") and value is not None}
        config = load_training_config(args.config, stage, overrides)
        torch.set_num_threads(1)
        torch.manual_seed(config.seed)
        device = torch.device(config.device)
        if stage == "stage1":
            from .training.stage1_flow import train_stage1

            train_stage1(config, device)
        else:
            from .training.stage2_mgda import train_stage2

            train_stage2(config, device, resume_checkpoint=args.resume_checkpoint)
