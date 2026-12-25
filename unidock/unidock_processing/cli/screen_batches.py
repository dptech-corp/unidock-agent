"""Overlap CPU preparation with raw-CNN screening on one GPU. Each YAML specifies one batch and output SDF."""


class CLICommand:
    """Prepare the next batch while the GPU runs the current one.

    Start a resident CNN server from the same installation on the selected GPU
    and set UD2_CNN_SOCKET. Supply free screening YAMLs with a receptor DMS,
    one uniquely named ligand SDF per batch, raw CNN ranking, num_pose=1,
    ff_minimize_steps=0 and distinct output files.
    """

    def add_arguments(parser):
        parser.add_argument("configs", nargs="+", help="Independent docking YAML files for one GPU")
        parser.add_argument("--retry-pool", type=int, default=48, help="Expanded pool per out-of-grid ligand")

    def run(args):
        from unidock_processing.core.batch_screen import screen_batches

        for stats in screen_batches(args.configs, args.retry_pool):
            print(f"{stats['output']}  {stats['ligands']} ligands  {stats['recovered']} recovered")
