"""Check the launch predicate and kernel extracts of both attention sweeps."""
from pathlib import Path
import sys


def kernel(root):
    path = Path(root) / 'src/ops/inkling2/prompt_attention.cu'
    text = path.read_text(encoding="utf-8")
    start = text.index("constexpr int kDim")
    return text[start:text.index("} // namespace\n\nbool inkling2_prompt_takes", start)]


def engine(t, b, sm, window, wide, narrow):
    # G3, wide allowed by the build. Index 9 denotes the new wide ordering.
    if 64 < t <= 128 and narrow > sm:
        return 8
    if b == 1 and not window and wide > sm:
        return 9
    if wide >= sm:
        return 8
    if narrow <= sm:
        return 5
    return 4


def sweep(t, b, sm, window, wide, narrow):
    broad = wide >= sm or (64 < t <= 128 and narrow > sm)
    ring = not broad and narrow <= sm
    deep = b == 1 and not window and wide > sm and not (64 < t <= 128 and narrow > sm)
    return 9 if deep else 8 if broad else 5 if ring else 4


if __name__ == "__main__":
    if len(sys.argv) not in (1, 3):
        raise SystemExit("usage: python verify_dispatch.py [base_dir patched_dir]")
    for name in ("screen.cu", "confirm.cu"):
        source = Path(__file__).with_name(name).read_text(encoding="utf-8")
        for root in sys.argv[1:]:
            if source.count(kernel(root)) != 1:
                raise RuntimeError(f"kernel mismatch in {name}")
    tested = 0
    for tokens in range(32, 5002):
        for batch in (1, 2, 4, 8):
            for sms in (18, 28, 34, 60, 68, 84, 170):
                for window in (0, 257):
                    args = (tokens, batch, sms, window,
                            8 * ((tokens * 3 + 127) // 128) * batch,
                            8 * ((tokens * 3 + 63) // 64) * batch)
                    if engine(*args) != sweep(*args):
                        raise RuntimeError(f"route mismatch for {args}")
                    tested += 1
    print(f"{tested} predicate checks, {2 * (len(sys.argv) - 1)} source comparisons")
