"""Example: run emotion recognition on an image.

Usage:
    poetry run python examples/inference_example.py --image path/to/image.jpg
    poetry run python examples/inference_example.py --image path/to/image.jpg --model b1
"""

import argparse

from grada_emotion import EmotionPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Facial emotion recognition inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        type=str,
        default="b4",
        choices=["b1", "b4"],
        help="Model variant",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device (cpu, cuda, cuda:0, ...)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.9,
        help="Face detection confidence threshold",
    )
    args = parser.parse_args()

    print(f"Loading {args.model.upper()} model on {args.device}...")
    predictor = EmotionPredictor(model_variant=args.model, device=args.device)

    print(f"Processing: {args.image}")
    results = predictor.predict_from_image(
        args.image, detection_threshold=args.threshold
    )

    if not results:
        print("No faces detected.")
        return

    for i, result in enumerate(results):
        print(f"\n--- Face {i + 1} ---")
        print("Expressions:")
        for emotion, prob in sorted(
            result.expressions.items(), key=lambda x: x[1], reverse=True
        ):
            bar = "#" * int(prob * 40)
            print(f"  {emotion:12s} {prob:.3f} {bar}")
        print(f"Valence: {result.valence:.3f}")
        print(f"Arousal: {result.arousal:.3f}")


if __name__ == "__main__":
    main()
