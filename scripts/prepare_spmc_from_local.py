"""
Convert SPMC-style test set into the layout DOVE's inference_script.py / eval_metrics.py expects.

Source layout (example):
    <src_root>/
        <clip_a>/
            <lq_folder>/   # e.g. input4 (x4 downsampled PNGs)
            <gt_folder>/   # e.g. truth
        <clip_b>/
            ...

Target layout:
    <dst_root>/SPMC/
        LQ-Video/<clip>.mp4     # lossless libx264 yuv444p crf=0 (fed to DOVE)
        GT/<clip>/*.png         # PNG frames (used by eval_metrics.py)
        GT-Video/<clip>.mp4     # (optional) lossless GT video
        LQ/<clip>/*.png         # (optional) LQ PNG symlinks

Only LQ-Video/ and GT/ are strictly needed. GT-Video / LQ can be skipped with --no-aux.

By default, frames are symlinked (no copy) to save disk. Use --copy to copy instead.
"""
import argparse
import os
import subprocess
from pathlib import Path

import imageio.v3 as iio
from PIL import Image


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def list_frames(folder: Path):
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])


def encode_lossless_video(frame_paths, out_path: Path, fps: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Read all frames into memory (SPMC clips are small, ~30 frames)
    frames = []
    for p in frame_paths:
        img = Image.open(p).convert("RGB")
        frames.append(__import__('numpy').array(img))
    iio.imwrite(
        str(out_path),
        frames,
        fps=fps,
        codec='libx264',
        pixelformat='yuv444p',
        macro_block_size=None,
        ffmpeg_params=['-crf', '0'],
    )


def link_or_copy_frames(frame_paths, dst_dir: Path, copy: bool):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in frame_paths:
        dst = dst_dir / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            import shutil
            shutil.copy2(src, dst)
        else:
            os.symlink(src.resolve(), dst)


def verify_scale(lq_frame: Path, gt_frame: Path, expected_scale: int):
    lq_w, lq_h = Image.open(lq_frame).size
    gt_w, gt_h = Image.open(gt_frame).size
    if gt_w != lq_w * expected_scale or gt_h != lq_h * expected_scale:
        actual_w = gt_w / lq_w
        actual_h = gt_h / lq_h
        raise ValueError(
            f"Scale mismatch: LQ={lq_w}x{lq_h}, GT={gt_w}x{gt_h}. "
            f"Expected x{expected_scale}, actual ~x{actual_w:.2f}/{actual_h:.2f}. "
            f"Use --upscale to match the correct folder (e.g. --lq_folder input4 --upscale 4)."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_root', required=True,
                        help='e.g. /mnt/HDD_raid1/yjcho/spmc_test_set')
    parser.add_argument('--dst_root', default='datasets/test',
                        help='Output root. Final path: <dst_root>/<dataset_name>/')
    parser.add_argument('--dataset_name', default='SPMC')
    parser.add_argument('--lq_folder', default='input4',
                        help='Subfolder name of LQ frames under each clip (e.g. input2/input3/input4)')
    parser.add_argument('--gt_folder', default='truth')
    parser.add_argument('--upscale', type=int, default=4,
                        help='Expected scale factor between LQ and GT. DOVE paper uses 4.')
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--copy', action='store_true', help='Copy frames instead of symlink')
    parser.add_argument('--no-aux', action='store_true',
                        help='Skip generating GT-Video and LQ PNG folders (only LQ-Video + GT)')
    parser.add_argument('--limit', type=int, default=0,
                        help='Only process first N clips (0 = all). For a smoke test.')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    src_root = Path(args.src_root)
    dst = Path(args.dst_root) / args.dataset_name
    lq_video_dir = dst / 'LQ-Video'
    gt_dir = dst / 'GT'
    gt_video_dir = dst / 'GT-Video'
    lq_dir = dst / 'LQ'

    clips = sorted([p for p in src_root.iterdir() if p.is_dir()])
    print(f"Found {len(clips)} clips under {src_root}")

    # Scale check on first clip
    first_lq_dir = clips[0] / args.lq_folder
    first_gt_dir = clips[0] / args.gt_folder
    if not first_lq_dir.exists():
        raise FileNotFoundError(f"LQ folder not found: {first_lq_dir}. "
                                f"Check --lq_folder (got '{args.lq_folder}'). "
                                f"Available: {[p.name for p in clips[0].iterdir() if p.is_dir()]}")
    if not first_gt_dir.exists():
        raise FileNotFoundError(f"GT folder not found: {first_gt_dir}")

    lq0 = list_frames(first_lq_dir)[0]
    gt0 = list_frames(first_gt_dir)[0]
    print(f"Sanity check on {clips[0].name}: LQ={Image.open(lq0).size}, GT={Image.open(gt0).size}")
    verify_scale(lq0, gt0, args.upscale)
    print(f"[OK] scale x{args.upscale} confirmed")

    if args.dry_run:
        print("Dry run: no files written.")
        return

    if args.limit > 0:
        clips = clips[:args.limit]
        print(f"Limiting to first {args.limit} clips.")

    for i, clip_dir in enumerate(clips):
        clip = clip_dir.name
        lq_src = clip_dir / args.lq_folder
        gt_src = clip_dir / args.gt_folder
        if not (lq_src.exists() and gt_src.exists()):
            print(f"[skip] {clip}: missing LQ or GT folder")
            continue
        lq_frames = list_frames(lq_src)
        gt_frames = list_frames(gt_src)
        if len(lq_frames) != len(gt_frames):
            print(f"[warn] {clip}: LQ={len(lq_frames)} vs GT={len(gt_frames)} frames")
        if not lq_frames:
            print(f"[skip] {clip}: no LQ frames")
            continue

        print(f"[{i+1}/{len(clips)}] {clip}  ({len(lq_frames)} frames)")

        # Required: LQ-Video (input to inference)
        encode_lossless_video(lq_frames, lq_video_dir / f"{clip}.mp4", args.fps)

        # Required: GT (PNG folders for eval)
        link_or_copy_frames(gt_frames, gt_dir / clip, args.copy)

        # Optional
        if not args.no_aux:
            encode_lossless_video(gt_frames, gt_video_dir / f"{clip}.mp4", args.fps)
            link_or_copy_frames(lq_frames, lq_dir / clip, args.copy)

    print(f"\nDone. Output layout:")
    print(f"  {lq_video_dir}/<clip>.mp4   (inference input)")
    print(f"  {gt_dir}/<clip>/*.png       (eval GT)")
    if not args.no_aux:
        print(f"  {gt_video_dir}/<clip>.mp4  (GT video)")
        print(f"  {lq_dir}/<clip>/*.png      (LQ PNG)")


if __name__ == '__main__':
    main()
