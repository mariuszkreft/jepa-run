# Viral-shorts JEPA engine — data path (working note, 2026-12-22)

## Claim
JEPA is the encoder, not the oracle. A "viral shorts engine" = 3 layers:
1. Representation: video-JEPA (use Meta V-JEPA 2 ViT-L, MIT, `facebook/vjepa2-vitl-fpc64-256`, HF/transformers `vjepa2`;
   fine-tune adapters on own corpus). Gives motion/pacing/cut-aware embeddings — CLIP is single-frame.
2. Outcome model: supervised head on OWN analytics (rank/percentile of performance within account-time cohorts).
   Labels are the bottleneck, not the encoder.
3. Context generator: topic brief → retrieval of nearest past winners in JEPA space → LLM writes
   hook (spoken + on-screen), beat sheet, shot list, edit recipe, caption → pre-flight scored by outcome model →
   publish → 1–3h early-signal check → weekly retrain. Bandit loop, not batch train.

## Data needed (per reel)
- original mp4 (no watermark), duration
- analytics snapshots: views/plays at 1–3h, 24h, 7d; avg watch time / completion; likes, comments, shares, saves, follows;
  % views from non-followers (reach) if available (IG Graph "reach" vs "follower reach"; TikTok Studio)
- metadata: posted_at, caption, hashtags, audio/music id, topic label (LLM), language
- derived: shot cuts (PySceneDetect cuts/sec, avg shot len), ASR transcript, OCR of on-screen text in first 3 s,
  face presence, motion energy, hook length, caption text length.
- IG: professional account + Graph API media insights (plays, reach, avg_watch_time, shares, saves); retention curve is
  app-only (screenshot / manual). TikTok: Display API gives totals; Studio adds avg watch time/full-watch rate.

## Normalization / evaluation (critical)
- Outcomes heavy-tailed → use percentile-rank / log views; z-score within 30-day cohorts (follower count drift, algo shifts).
- Time-based split: train older reels, test newest 20%. Metrics: Spearman, precision@top-decile lift vs random.
- Selection bias: only posted reels exist; deliberate variation (A/B hooks, planned topics) needed for causal-ish reads.
- Baseline FIRST: frozen features (V-JEPA2 + SigLIP + audio CLAP + structural) → GBM ranker. Only then JEPA finetune.
- Rule of thumb: ~300–500 labeled reels = baseline possible; 2000+ = interesting; 5–10k+ = JEPA finetune worth it.
- Practical goal: raise hit rate / top-quartile share, not "guarantee viral". Early 1–3h velocity as decision signal.

## Literature anchors
- arXiv 2410.00289 "Delving Deep into Engagement Prediction of Short Videos": 90k Snapchat UGC videos; NAWP + ECR metrics;
  content features predict engagement (MOS/video-quality does not correlate).
- arXiv 2501.01422 multimodal popularity prediction (views/likes/comments/shares).
- Video-JEPA: V-JEPA 2 (Meta 2025), HF facebook/vjepa2-vitl-fpc64-256 (ViT-L, MIT), ViT-g 1B available; V-JEPA (2404.08471).
- "Engagement Prediction of Short Videos with Large Multimodal Models" ICCVW 2025 (VQualA).

## Experiment infra (m2.2, 3090)
- repo mariuszkreft/jepa-run: Dockerfile (pytorch 2.5.1-cu124, transformers 4.55.2, robosuite 1.4.0, mujoco 2.3.7,
  LIBERO tarball at /opt/LIBERO on PYTHONPATH), fetch_data.py.
- host dir /srv/jepa-open mounted at /work in container `jepa` (image jepa-run:3); data at /work/data/libero/{libero_spatial,libero_object,libero_goal,libero_10} (34 GB);
  siglip at /work/models/siglip-base-patch16-224; symlinks data/model into /opt/open_solved_jepa.
- run: docker exec -d -e PYTHONPATH=/opt/LIBERO -e LIBERO_CONFIG_PATH=/work/.libero_cfg -e MUJOCO_GL=egl jepa sh -c
  "cd /opt/open_solved_jepa && python src/train.py --modes visual_intact,frame_align,platonic_intact --train-demos 20 --val-demos 4 --steps 2200 --batch-size 64 --out-dir /work/runs > /work/train.log 2>&1; echo TRAINDONE >> /work/train.log"
- OOM at batch 128: m2.2 3090 has 17.3 GB used by another tenant (free ~7 GB); batch 64 fits.
- eval: src/eval_offline.py --runs-dir /work/runs --out-json ...; src/eval_mujoco.py --runs-dir /work/runs --episodes-per-task 3