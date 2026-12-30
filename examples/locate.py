"""Create one native localization request. No Python dependencies."""
import argparse
import base64
import json
from pathlib import Path


def image_data(path):
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("Use a PNG or JPEG image.")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_request(path, target, video=False, *, image_max_pixels=None, coarse_to_fine=False):
    if not path.is_file():
        raise ValueError(f"Cannot read {path}")
    if not target.strip():
        raise ValueError("Describe the object or event to locate.")
    if video:
        if image_max_pixels is not None or coarse_to_fine:
            raise ValueError("--image-max-pixels and --coarse-to-fine are only supported for --image.")
        return {
            "state": "Locate the requested event in the video.",
            "videos": [{"path": str(path.resolve())}],
            "questions": {
                "event": {"type": "temporal_grounding", "video": 0, "instructions": target}
            },
        }
    request = {
        "state": "Locate the requested object in the image.",
        "questions": {"object": {"type": "bbox", "image": 0, "instructions": target}},
        "images": [image_data(path)],
    }
    if image_max_pixels is not None:
        if isinstance(image_max_pixels, bool) or not isinstance(image_max_pixels, int) or not (65_536 <= image_max_pixels <= 3_276_800):
            raise ValueError("image_max_pixels must be an integer in [65536, 3276800].")
        request["image_max_pixels"] = image_max_pixels
    if coarse_to_fine:
        request["coarse_to_fine"] = {"enabled": True}
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="PNG or JPEG file")
    source.add_argument("--video", type=Path, help="Video file readable by FFmpeg")
    parser.add_argument("--image-max-pixels", type=int, default=None, help="Optional image pixel budget (65536..3276800)")
    parser.add_argument("--coarse-to-fine", action="store_true", help="Enable opt-in coarse_to_fine localization")
    parser.add_argument("target", help="Description of the object or event")
    args = parser.parse_args()
    try:
        request = make_request(
            args.image or args.video,
            args.target,
            video=args.video is not None,
            image_max_pixels=args.image_max_pixels,
            coarse_to_fine=args.coarse_to_fine,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    # ASCII escapes keep non-ASCII filenames intact through Windows pipelines.
    print(json.dumps(request, ensure_ascii=True))


if __name__ == "__main__":
    main()
