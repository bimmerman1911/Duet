# Duet

Local Python prototype for comparing synthetic adult portraits. Tested API and simulated session flow. Intel Arc generation requires validation on hardware.

## Ubuntu 24.04 desktop
Install Intel compute drivers per https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html and use Python 3.12. Run from this directory.

    sudo apt install python3-venv
    bash install.sh
    source .venv/bin/activate
    python -m unittest
    bash start.sh

Open http://127.0.0.1:8000. Select gender and target ages (20–80). The server generates 30 new portraits. Everyone alternates women and men. The first pair appears after two images finish. If you catch up, the next pair appears automatically. Model downloads on first use take several GB. Age and presentation are prompt targets, not verified demographics. To use the CPU run DUET_DEVICE=cpu bash start.sh.

One local server process and one generator at a time. No authentication or TLS. Keep private. Refresh to reconnect. Server restarts interrupt generation. Old shared-library sessions are retired and shared files under data/ are left untouched.

## Refinement and storage

Tap a portrait for a normal vote or use **♥ Love** to select it with four times the vote weight. This updates both the current ranking and the direction carried into the next generation. A strong vote is not a permanent lock.

Use **Bad render** below a distorted image before voting. Duet keeps the other portrait on the same side and replaces the flagged one. In refinement only the challenger has this button. A skip leaves votes, learned traits, accuracy and the favourite unchanged. Duet draws from ready portraits when possible and generates an extra screened portrait to keep the round count intact. After generation has finished, a replacement may require reloading the models. Skipping does not delete copies saved to the gallery.

Click a previous favourite or saved image to see it in Duet. Use **Close**, press Escape or tap outside the viewer to return.

Once generation finishes, choose **Refine** on a top pick. That portrait becomes the defending favourite on the left. Compare it with 12 challengers in turn. Choosing the right portrait replaces the favourite. Left or Equal keeps it. All challengers are generated from scratch within the session age range and the selected portrait’s target gender. Check **Keep challenging my favourite** during refinement to start the next set automatically after the last choice. It defaults to off and applies to this page only. Each new set still has to load the models. CLIP cosine similarity of 0.96 or above against the starting favourite or another challenger in this batch triggers a retry. This is a visual heuristic, not identity verification. Choose Refine again to begin another generation.

After two new portraits are ready, Duet archives the selected pick for the history gallery, discards the old batch and summarizes votes as a preference vector. A failed start retains the old batch. Delete session removes the current batch, archived favourites and session record. Files are in data/batches and sessions in data/local.sqlite. The standalone generate.py CLI writes to a separate library that the web app ignores.

## Learning from choices

Each vote updates a session-local logistic preference model over the requested facial features, hair, expression, build and several combinations. The model learns from differences between the two prompts. Love uses four times the likelihood weight. Equal pushes the estimated gap toward zero. Neither gives both prompts negative evidence. Gallery actions never train the model. The current batch's old prompts can be recovered when upgrading, but earlier deleted prompts cannot be reconstructed.

The worker reads an atomic snapshot before each new inference. It briefly pauses at four outstanding opening portraits or three challengers, then finishes the batch after 30 seconds without a profile update. Images already generated or in progress keep their original prompts. A changed favourite influences the next request without rewriting the image currently being rendered.

- Guided requests compare 32 possible prompts cheaply, sampling around the learned trait scores.
- Some challengers share up to three traits with the current favourite and vary uncertain traits.
- Independent exploration starts at about one in five slots, increasing to one in three after six consecutive defences and one in two after ten. Age limits, requested moods, gender and the body-size rotation still apply.
- Duet also ranks finished portraits from their CLIP embeddings and the trait scores. The first few pairs prioritise visual diversity. In refinement, the next available challenger maximises estimated improvement over the favourite using the Gaussian process on embeddings. The displayed pair stays fixed until you vote.

Open **What Duet is learning** for tentative associations supported by at least three comparisons. Counts show exposure, not statistical confidence. Requested features may not appear in the rendered image, and one long-standing favourite can dominate the data. A prediction is stored before each choice when the scores differ. The dashboard compares accuracy on decisive votes with chance in the opening and with always keeping the favourite in refinement. It also shows how often each strategy displaced the favourite. Those groups face different opponents, so their rates are descriptive.

Run `python simulate.py` for a reproducible synthetic check of prompt selection against random prompts. It assumes hidden trait preferences and noise. The random comparison faces the same reigning favourite on each trial. Only the adaptive vote updates that favourite. It does not evaluate the image generator or predict a real user's results.

Model terms and limitations apply separately. See https://huggingface.co/openai/clip-vit-base-patch32 and the model sources below before use. No model weights, user sessions or generated images belong in Git.

## Portrait quality

All portraits use Realistic Vision V6 B1 at 512×640 with 22 steps. For each six regular slots Duet requests one slim, two midrange and three fuller builds. The fuller prompts also discourage a skinny appearance. These targets do not guarantee visible proportions. Look & mood is optional. Leave everything unchecked for the usual range of expressions. Multiple choices rotate across portraits and carry into refinement. Sexy uses subtle facial expressions while keeping the same clothing and safety checks. CLI example: python generate.py --mood happy --mood sweet

Additional model sources and terms:
- https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE
- https://huggingface.co/stabilityai/sd-vae-ft-mse
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

### Portrait matching
Duet screens each generated portrait before saving. CLIP compares the full image and central crop against paired text descriptions. Ambiguous or opposite matches trigger another seed for the same requested category, with a total budget of four attempts per requested image on average. This similarity check can misclassify appearances and bias the set of portraits. It does not establish identity or age. Existing sessions retain their previously generated images.

### Content screening and reset
The generator requests waist-up, fully clothed portraits. Before saving, it runs [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) locally on CPU on both the full image and a lower crop. The first run downloads additional weights. Either score at or above 0.05, invalid scores or a blank image trigger rejection. A missing model stops generation. Screening is probabilistic and can miss inappropriate images or reject acceptable ones. Unscreened sessions require a reset.

Delete session & start over stops the worker and removes the current session’s batch, partial files, archive, database record and any orphan batches marked as belonging to it. Old shared-library files referenced by this session are removed only if no other session references them. Other sessions, unrelated standalone files, the database container and downloaded models remain.

## Saved gallery

Use Save under a comparison, top pick or previous favourite without voting. Open Gallery to view, remove or download the saved JPEGs as a ZIP. Saved copies in data/local.sqlite survive refinement and session deletion. A browser cookie grants access for one year from the last gallery visit. Clearing cookies or switching browser profiles loses access without removing the stored copies. Download a ZIP first and use Remove for copies you want deleted.
