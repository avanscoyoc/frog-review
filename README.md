# Frog call labeling protocol

We're building a training dataset for a California frog call classifier to improve frog monitoring. You'll label short audio clips from your own recordings, and the labels you save become the positive (frog) and negative (no frog) examples. Thanks for helping to create an open source classifier for all to use!

## Set up

1. **Download.** Run `git clone https://github.com/avanscoyoc/frog-review.git`, or click **Code → Download ZIP** on GitHub and unzip it.
2. **Install [pixi](https://pixi.sh)** (once), then close and reopen your terminal.
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"`
3. **Start JupyterLab.** In the repo folder, run `pixi run jupyter`. The first run installs everything, which takes a few minutes, then JupyterLab opens in your browser.
```bash
cd path/to/downloaded/repo/frog-review
pixi run jupyter
```

## Overview

Open `frog_sampling.ipynb`, fill in the settings in step 1, and click **Run All**. Run all cells again whenever you come back; it never repeats or loses work.

1. **Sample.** Step 1 needs a short name for your dataset, your name and initials, where your audio is, how your files are named, and your time zone. Optionally limit sampling to certain `SITES`, `HOURS` or `MONTHS`, for example sites near ponds and night hours. For each site, it picks 5 nights spread across your recordings and 5 random 10-second clips spread through each night, at least 60 seconds apart (up to 25 per site).
2. **Annotate.** Label every clip in the annotator that opens in step 2.
3. **Export.** Once every clip is labeled, run all cells again. Step 3 zips your clips and labels in `exports/`. Send us that zip file.

**Need more clips?** Once every clip is labeled, set `ROUNDS = 2` in step 1 and run all cells again. This adds up to 25 more clips per site, from nights not sampled yet. A site stops at 75 clips.

## Labeling a clip

Listen to the whole 10 seconds and look at the spectrogram, then answer **Any frog call in the window?**

| If… | Then… |
|---|---|
| A frog calls anywhere in the clip | Click to center the yellow 3-second window on the **clearest** frog call. Answer **Yes**. Select additional species and clarity of each call.|
| No frog calls anywhere in the clip | Don't place a window. Answer **No**. |
| You can't tell whether a sound is a frog | Center the window on that sound. Answer **Unsure**. A wrong Yes or No harms the model more than an Unsure does. |
| Distorted (clipped) audio, a dead or silent microphone, or noise that hides everything | Answer **Recording unusable**. |

Whatever your answer, tick every non-frog sound you hear anywhere in the 10 seconds. Click **Submit** to save. Add notes for anything unusual. Your answers save as you go, so you can stop and come back later.

## Ready to annotate a new dataset?

Change `SOURCE`, and update the input settings in step 1 of the notebook. This will create a new export subfolder for your new dataset. Repeat the protocol above.

## Please don't

- Skip clips. Answer **Unsure** instead.
- Edit `segments.csv`, rename audio files, or edit the output file by hand.
- Edit `config/sampling.yaml`. It holds the sampling design, which is the same for everyone.
- Change `SOURCE`, `PATH_PATTERN`, `SITES`, `HOURS`, `MONTHS` or the time settings in step 1 after your first round. Doing so will create a second dataset.

## Methods

**Data selection.** Clips for annotation were selected by stratified random sampling, separately at each site. Sampling was restricted to sites, months, and hours when frogs were likely to be calling (e.g., sites adjacent to ponds, March–May, 18:00–06:00 local time). Recording times were read from file names and converted to local time. Each night ran from 12:00 to 12:00 the next day. Recordings without a timestamp were not limited by month or hour, and each counted as its own night. At each site, nights with eligible audio were sorted by date and split into five consecutive groups of equal size. One night was drawn at random from each group. Each selected night's eligible audio was pooled across recordings and split into five equal strata. One 10-s clip was drawn at random from each stratum, with at least 60 s between clips. This gave up to five clips per night and 25 per site. Nights with too little audio, and sites with fewer than five eligible nights, gave fewer clips. When more labeled data were needed, extra rounds of up to 25 clips per site used the same design. These rounds drew from unsampled nights first and excluded audio within 60 s of earlier clips. Each site was capped at 75 clips to keep the dataset balanced and not dominated by a single site or recording. A fixed random seed made the sample reproducible.

**Annotation.**

Clips were annotated in Jupyter notebooks using jupyter-bioacoustic (v0.9.3). For each 10-s clip, annotators listened to the full clip while viewing its spectrogram and recorded whether a frog was calling. If a frog called anywhere in the clip, the annotator centered a fixed 3-s window on the clearest call and identified every frog species calling within the window (up to three). A call counted as within the window if at least half of the call fell inside. Each species call in the window was rated as clear (standing out from the background) or faint (barely distinguishable). Calls that were clearly frogs but could not be identified to species were labeled as unknown frog. Annotators were instructed to label a clip as unsure, placing the window on the sound in question and giving a reason, whenever they were in doubt rather than guess. Clips with no frog call anywhere within the 10 s were labeled negative. For every clip, annotators recorded whether any of the following non-frog sounds were present in the 10 s: insects, birds or mammals, rain, wind, flowing water, human noise (voices, traffic or machinery), and handling or microphone noise. They labeled a clip as unusable when distortion (clipping), microphone failure or noise obscured it. Training examples were 3-s windows: the annotated windows served as positives, and the central 3 s of each negative clip as negatives. Unsure and unusable clips were excluded.
