import argparse

from animagic.blender_runner import _to_args


def test_negative_facing_direction_is_an_argument_value():
    parser = argparse.ArgumentParser()
    parser.add_argument('--front')
    parser.add_argument('--tracking-images', action='store_true')
    args = parser.parse_args(_to_args({'front': '-y', 'tracking_images': True, 'skip': None}))
    assert args.front == '-y'
    assert args.tracking_images
