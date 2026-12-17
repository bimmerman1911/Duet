# Duet

Local Python prototype for comparing synthetic adult portraits. Tested API and simulated session flow. Intel Arc generation requires validation on hardware.

## Ubuntu 24.04 desktop
Install Intel compute drivers per https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html and use Python 3.12. Run from this directory.

    sudo apt install python3-venv
    bash install.sh
    source .venv/bin/activate
    python -m unittest
    bash start.sh

Open http://127.0.0.1:8000. Select gender and target ages (25–80). The server generates 30 new portraits. Everyone alternates women and men. The first pair appears after two images finish. If you catch up, the next pair appears automatically. Model downloads on first use take several GB. Age and presentation are prompt targets, not verified demographics. To use the CPU run DUET_DEVICE=cpu bash start.sh.

One local server process and one generator at a time. No authentication or TLS. Keep private. Refresh to reconnect. Server restarts interrupt generation. Old shared-library sessions are retired and shared files under data/ are left untouched.

## Refinement and storage

Tap a portrait for a normal vote or use **♥ Love** to select it with four times the vote weight. This updates both the current ranking and the direction carried into the next generation. A strong vote is not a permanent lock.

Once generation finishes, choose **Refine** on a top pick. That portrait becomes the defending favourite on the left. Compare it with 12 challengers in turn. Choosing the right portrait replaces the favourite. Left or Equal keeps it. All challengers are generated from scratch within the session age range and the selected portrait’s target gender. Eight inherit two or three descriptors from its original prompt and four use independent prompts. If the same pick returns, the next batch has six independent prompts, then twelve for further repeats. The preference model still ranks available candidates. CLIP cosine similarity of 0.96 or above against the starting favourite or another challenger in this batch triggers a retry. This is a visual heuristic, not identity verification. Choose Refine again to begin another generation.

After two new portraits are ready, Duet archives the selected pick for the history gallery, discards the old batch and summarizes votes as a preference vector. A failed start retains the old batch. Delete session removes the current batch, archived favourites and session record. Files are in data/batches and sessions in data/local.sqlite. The standalone generate.py CLI writes to a separate library that the web app ignores.

Initial comparisons maximize diversity among available CLIP embeddings. Later comparisons use a Gaussian process with pairwise logistic likelihood, approximate posterior and uncertainty bonus. Refined comparisons incorporate the saved preference direction. Results are exploratory.

Model terms and limitations apply separately. See https://huggingface.co/stabilityai/sd-turbo and https://huggingface.co/openai/clip-vit-base-patch32 before use. No model weights, user sessions or generated images belong in Git.

## Portrait quality

All portraits use Realistic Vision V6 B1 at 512×640 with 22 steps. Look & mood is optional. Leave everything unchecked for the usual range of expressions. Multiple choices rotate across portraits and carry into refinement. Sexy uses subtle facial expressions while keeping the same clothing and safety checks. CLI example: python generate.py --mood happy --mood sweet

Additional model sources and terms:
- https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE
- https://huggingface.co/stabilityai/sd-vae-ft-mse
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

### Portrait matching
Duet screens each generated portrait before saving. CLIP compares the full image and central crop against paired text descriptions. Ambiguous or opposite matches trigger another seed for the same requested category, with a total budget of four attempts per requested image on average. This similarity check can misclassify appearances and bias the set of portraits. It does not establish identity or age. Existing sessions retain their previously generated images.

### Content screening and reset
The generator requests tightly framed, fully clothed portraits. Before saving, it runs [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) locally on CPU on both the full image and a lower crop. The first run downloads additional weights. Either score at or above 0.05, invalid scores or a blank image trigger rejection. A missing model stops generation. Screening is probabilistic and can miss inappropriate images or reject acceptable ones. Unscreened sessions require a reset.

Delete session & start over stops the worker and removes the current session’s batch, partial files, archive, database record and any orphan batches marked as belonging to it. Old shared-library files referenced by this session are removed only if no other session references them. Other sessions, unrelated standalone files, the database container and downloaded models remain.

## Saved gallery

Use Save under a comparison, top pick or previous favourite without voting. Open Gallery to view, remove or download the saved JPEGs as a ZIP. Saved copies in data/local.sqlite survive refinement and session deletion. A browser cookie grants access for one year from the last gallery visit. Clearing cookies or switching browser profiles loses access without removing the stored copies. Download a ZIP first and use Remove for copies you want deleted.
