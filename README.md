# Duet

Local Python prototype for comparing synthetic adult portraits. Tested API and simulated session flow. Intel Arc generation requires validation on hardware.

## Ubuntu 24.04 desktop
Install Intel compute drivers per https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html and use Python 3.12. Run from this directory.

    sudo apt install python3-venv
    bash install.sh
    source .venv/bin/activate
    python -m unittest
    bash start.sh

Open http://127.0.0.1:8000. Select gender and target ages (20–80). Duet keeps generating as you choose. Everyone alternates women and men. The first pair appears when two portraits pass screening. During startup the bar tracks the current render's 22 steps. The ready count tracks accepted portraits. A retry restarts the bar and shows why the previous attempt was skipped. If the generator exits unexpectedly, the page displays the exit reason when available and offers **Retry generation**. If you catch up, the next pair appears automatically. Model downloads on first use take several GB. Age and presentation are prompt targets, not verified demographics. To use the CPU run DUET_DEVICE=cpu bash start.sh.

One local server process and one generator at a time. No authentication or TLS. Keep private. Refresh to reconnect. Server restarts interrupt generation. Old shared-library sessions are retired and shared files under data/ are left untouched.

## Continuous comparisons

Tap a portrait, swipe or use the arrow keys. The first portrait you choose becomes your favourite on the left. Choose the challenger on the right to replace it immediately. Left or Equal keeps your favourite. Before you have a favourite, Equal or Neither brings up a fresh pair. **♥ Love** gives your choice four times the usual learning weight.

Use the flag on a distorted portrait to replace it without voting. Once you have a favourite only the challenger has this button. Skipping leaves the other portrait, preferences, prediction accuracy and comparison count unchanged.

Expand **Previous favourites** to view or save portraits that lost their place. This history is for viewing only. Use Close, Escape or tap outside the viewer to return. You can close the page and come back in the same browser. An older session resumes from its chosen favourite or its most recent decisive vote.

The worker prepares up to four initial portraits, then keeps up to three challengers available including the one shown. When the queue is full it stops rendering and releases the models after 90 idle seconds. A new choice automatically restarts generation as needed. If generation fails, **Retry generation** keeps your progress. CLIP cosine similarity of 0.96 or above against the current favourite at planning time or a recent portrait triggers a retry. This is a visual heuristic, not identity verification.

To limit memory and disk use, Duet periodically summarises older comparisons and removes ordinary spent portraits. Your preference profile, current favourite, previous favourites and unseen portraits stay available. Deleting the session removes its working files and session history. Saved gallery copies remain. Files are in data/batches and sessions in data/local.sqlite. The standalone generate.py CLI writes to a separate library that the web app ignores.

## See more

Choose **See more** below a portrait or inside the viewer for a saved or previous favourite. [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) makes six 512 × 512 headshots from the original face. Duet runs [Real-ESRGAN General x4v3](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md) on each one, downsamples the 4× result to 768 × 768 and blends 40% of it with 60% of the resized native view. The desktop viewer displays each headshot at 512 × 512 CSS pixels beside the six thumbnails. On narrower screens the thumbnails move below the preview and the preview scales down if needed. It turns the head left and right, looks up, smiles, laughs and tries a serious expression. Tap a thumbnail or use the arrow keys to view a finished image. **Original** returns to the source. Closing the popup cancels remaining work and keeps finished views. **Retry missing** requests only the empty slots.

Installations with the previous **See more** feature already have the dependencies. Older installations without OpenCV need this command once from the Duet directory.

    .venv/bin/python -m pip install 'opencv-python-headless>=4.12,<5'

The first enhancement downloads about 5 MB of weights from the official Real-ESRGAN release into the PyTorch checkpoint cache. Duet verifies the checksum before loading. See [the Real-ESRGAN license](licenses/Real-ESRGAN.txt). Enhancement runs locally on the view device, with CPU fallback. It can add plausible detail or introduce artifacts. Both native and enhanced images must pass the content and likeness checks before display. If enhancement fails, Duet can show the checked native version and try again on the next visit. Existing 512 × 512 views are reused as inputs. Completed 768 × 768 views are cached separately. Comparison portraits and gallery ZIPs stay unchanged.

The first request downloads about 520 MB of [LivePortrait weights](https://huggingface.co/KlingTeam/LivePortrait/tree/main/liveportrait), plus any missing OpenCV and content screening models. Processing is local. The comparison worker finishes its current inference and yields the GPU. The view worker encodes the face once and applies each motion independently to the same features. Unsupported XPU operations can fall back to CPU. To run just the view worker on CPU, start Duet with `DUET_VIEWS_DEVICE=cpu bash start.sh`. Regular portraits stay at 512 × 640 and 22 steps. Normal generation resumes as needed. Viewing has no effect on votes, preferences or challengers.

[YuNet](https://huggingface.co/opencv/face_detection_yunet) locates a single face. Each view must pass the content screen and a local [SFace](https://huggingface.co/opencv/face_recognition_sface) similarity check. The worker rejects near-duplicate frames and retries with smaller motions. After three failed attempts it leaves the slot empty. Similarity is a heuristic. Large turns, teeth and occlusions can be inaccurate, especially when the original face is small or already turned. The LivePortrait cache is separate from previous versions. See [model sources and license](liveportrait/SOURCES.md).

Only portraits in the active session, its history or the current browser's gallery can be used as references. Session view caches live under the session directory. Saving a portrait also copies any views already completed to its gallery cache. Removing a gallery item removes its gallery views. ZIP export still contains the original saved portraits. The viewer does not add a face embedding to the stored portrait metadata.

## Learning from choices

Each vote updates a session-local logistic preference model over the requested facial features, hair, expression, build and several combinations. The model learns from differences between the two prompts. Love uses four times the likelihood weight. Equal pushes the estimated gap toward zero. Neither gives both prompts negative evidence. Gallery actions never train the model. The current batch's old prompts can be recovered when upgrading, but earlier deleted prompts cannot be reconstructed.

The worker reads an atomic snapshot before each new inference. Images already generated or in progress keep their original prompts. A changed favourite influences the next request without rewriting the image currently being rendered.

- Guided requests compare 32 possible prompts cheaply, sampling around the learned trait scores.
- Some challengers share up to three traits with the current favourite and vary uncertain traits.
- Independent exploration starts at about one in five slots, increasing to one in three after six consecutive defences and one in two after ten. Age limits, requested moods, gender and the body-size rotation still apply.
- Duet also ranks finished portraits from their CLIP embeddings and the trait scores. The first few pairs prioritise visual diversity. After the first choice, the next available challenger maximises estimated improvement over the favourite using the Gaussian process on embeddings. The displayed pair stays fixed until you vote.

Open **What Duet is learning** for tentative associations supported by at least three comparisons. Counts show exposure, not statistical confidence. Requested features may not appear in the rendered image, and one long-standing favourite can dominate the data. A prediction is stored before each choice when the scores differ. The dashboard compares accuracy on decisive votes with chance in the opening and with always keeping the favourite against challengers. It also shows how often each strategy displaced the favourite. Those groups face different opponents, so their rates are descriptive.

Run `python simulate.py` for a reproducible synthetic check of prompt selection against random prompts. It assumes hidden trait preferences and noise. The random comparison faces the same reigning favourite on each trial. Only the adaptive vote updates that favourite. It does not evaluate the image generator or predict a real user's results.

Model terms and limitations apply separately. See https://huggingface.co/openai/clip-vit-base-patch32 and the model sources below before use. No model weights, user sessions or generated images belong in Git.

## Portrait quality

All comparison portraits use Realistic Vision V6 B1 at 512 × 640 with 22 steps. On Intel XPU the worker uses the pipeline’s default attention implementation. If it encounters a memory limit or an unsupported attention operation, it tries the same seed with attention slicing and retains that setting for the rest of the worker’s lifetime. For each six regular slots Duet requests one slim, two midrange and three fuller builds. The fuller prompts also discourage a skinny appearance. These targets do not guarantee visible proportions. Look & mood is optional. Leave everything unchecked for the usual range of expressions. Multiple choices rotate across portraits and apply to new challengers. Sexy uses subtle facial expressions while keeping the same clothing and safety checks. CLI example: python generate.py --mood happy --mood sweet

Additional model sources and terms:
- https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE
- https://huggingface.co/stabilityai/sd-vae-ft-mse
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

### Portrait matching
Duet checks the length of each prompt with the pipeline tokenizer, trimming optional styling and scene details as needed. Men’s prompts describe build, torso and clothing before facial details, using the same body-size rotation as other portraits. A failed portrait match changes the grooming cue. A conflicting torso match prompts a different cut of outerwear. A failed content check triggers more covering clothing on the next attempt.

Duet screens each generated portrait before saving. CLIP compares the full image and central crop against paired text descriptions. For men, including men in Everyone mode, it also compares a lower crop with descriptions of clothed torsos in the same model pass. A strong conflict triggers a retry. A borderline portrait can pass when both original views favour the request and adding the lower crop brings the combined margin to 0.01 or higher. Unresolved matches trigger another seed for the same requested category, with a limit of twelve attempts per portrait in continuous mode. This similarity check can misclassify appearances and bias the set of portraits. It does not establish identity or age. Existing sessions retain their previously generated images.

### Content screening and reset
The generator requests waist-up, fully clothed portraits. Before saving, it runs [Falconsai/nsfw_image_detection](https://huggingface.co/Falconsai/nsfw_image_detection) locally on CPU on both the full image and a lower crop. The first run downloads additional weights. Either score at or above 0.05, invalid scores or a blank image trigger rejection. A missing model stops generation. Screening is probabilistic and can miss inappropriate images or reject acceptable ones. Unscreened sessions require a reset.

Delete session & start over stops the worker and removes the current session’s batch, partial files, archive, database record and any orphan batches marked as belonging to it. Old shared-library files referenced by this session are removed only if no other session references them. Other sessions, unrelated standalone files, the database container and downloaded models remain.

## Saved gallery

Use Save under a portrait or previous favourite without voting. Open Gallery to view, remove or download the saved JPEGs as a ZIP. Saved copies in data/local.sqlite survive session deletion. A browser cookie grants access for one year from the last gallery visit. Clearing cookies or switching browser profiles loses access without removing the stored copies. Download a ZIP first and use Remove for copies you want deleted.
