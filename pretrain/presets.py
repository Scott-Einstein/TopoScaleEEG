"""V3 ablation presets. Individual loss weights can be overridden from the CLI."""
import math


def configure(args, parser):
    preset = args.preset
    if args.legacy:
        preset = args.preset = 'v2'
    def choose(key, default):
        if getattr(args, key) is None:
            setattr(args, key, default)
    combined = preset in ('K', 'full')
    choose('latent_weight', .5 if preset in ('A','H','I','J','K','full') else 0.)
    choose('cons_weight', .2 if preset in ('B','H','J','K','full') else 0.)
    choose('cov_weight', .2 if preset in ('C','I','J','K','full') else 0.)
    choose('sleep_weight', .2 if combined or preset == 'F' else 0.)
    choose('wave_weight', .5 if preset in ('G','full') else 1.)
    choose('adapter_dim', 32 if combined or preset == 'D' else 0)
    choose('sleep_mask', combined or preset == 'E')
    choose('augment', args.cons_weight > 0)
    choose('datasets', ['mixed'])
    if preset != 'v2':
        if not args.align_mi and not args.band and not args.broadband:
            args.band = [1.,40.]
    for key in ('car', 'demean', 'symmetry', 'spectral', 'match_motor_steps'):
        choose(key, preset != 'v2' and not (key == 'symmetry' and args.no_topology))
    if args.align_mi and args.broadband or args.band and args.broadband:
        parser.error('Choose --band, --align-mi or --broadband')
    if args.adapter_dim < 0 or args.probe_every < 0:
        parser.error('adapter-dim and probe-every must be nonnegative')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        parser.error('--stop-after must be within the training schedule')
    if not 0 <= args.ema_start <= args.ema_end < 1:
        parser.error('Invalid EMA schedule')
    if args.resume and args.check:
        parser.error('Use --check with an empty output directory')
    if any(not math.isfinite(value) or value < 0 for key,value in vars(args).items() if key.endswith('_weight')):
        parser.error('Loss weights must be nonnegative and finite')
    if args.bf16 and not args.device.startswith('cuda'):
        parser.error('--bf16 requires CUDA')
