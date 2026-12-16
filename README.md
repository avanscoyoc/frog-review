# Frog call labeling protocol

We're building a training dataset for a California frog call classifier to improve frog monitoring. You'll label short audio clips from your own recordings, and the labels you save become the positive (frog) and negative (no frog) examples. We also are labeling any background noises in the clips to ensure the model training is robust. Thanks for helping to create an open source classifier for all to use!

## Set up

1. **Download.** Run `git clone https://github.com/avanscoyoc/frog-review.git`, or click **Code → Download ZIP** on GitHub and unzip it.
2. **Install [pixi](https://pixi.sh)** (once), then close and reopen your terminal.
   - macOS or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"`
3. **Start JupyterLab.** In the repo folder, run `pixi run jupyter`. The first run installs everything, which takes a few minutes, then JupyterLab opens in your browser.

## Protocol

1. Open `frog_sampling.ipynb`
2. In step 1, add a name for your dataset, the data owner's name, your initials, your audio folder, and your file name pattern. Optional: set how dates and times appear in your file names, and `SITES`, `HOURS` or `MONTHS` if you know where/when in your data set frogs most likely call.
3. Run all cells to automatically sample random clips across all sites and recordings. 
4. Label the clips in the annotator: 
   - Listen to the whole 3 seconds and look at the spectrogram.
   - Tag every frog and non-frog sound you hear. Add notes for anything unusual. 
   - Leave it blank if none apply. 
   - Select "Unsure" if ANY tag might be incorrect, to ensure model quality.
   - Click **Submit** to save. 
   *Answers save as you go, so you can stop and come back later.*
5. Run the export cell, send us the zip file in `exports/`

**Need more clips?** Once every clip is labeled, set `ROUNDS = 2` in step 1 and run all cells again. This adds up to 25 more clips per site, from nights not sampled yet. A site stops at 75 clips.

**Ready to annotate a new dataset?** Change `DATASET_NAME`, and update the other settings in step 1 of the notebook. This will create a new export subfolder for your new dataset. Repeat the protocol above.
