# Duet

Local Python prototype for comparing synthetic adult portraits. Tested API and simulated session flow. Intel Arc generation requires validation on hardware.

## Ubuntu 24.04 desktop
Install Intel compute drivers per https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html and use Python 3.12. Run from this directory.

    sudo apt install python3-venv
    bash install.sh
    source .venv/bin/activate
    python -m unittest
    python generate.py --count 2

The initial run downloads multiple GB from Hugging Face. Check the printed device name and warm timings. If XPU fails try --device cpu (slow, separate full precision weights). Completed portraits appear automatically. Older .skip markers remain respected. No portraits are included. Age and gender filters use generation targets, not verified demographics. Targets are 25–80. The default two images are one per gender at age 35. Choose Everyone and include 35 to compare them.

    python generate.py --count 60 --gender women --age 35 --seed 100
    python generate.py --count 60 --gender men --age 35 --seed 200
    bash start.sh

Visit http://127.0.0.1:8000. Vary --age and use unique seed ranges for more variety. For a trusted private LAN use .venv/bin/python -m uvicorn app:app --host 0.0.0.0 and visit the computer's LAN IP on port 8000. No authentication or TLS, never expose publicly. Session keys live in browser local storage. Choices are in data/local.sqlite. Delete a session from that browser. Portrait files remain on disk.

## How it works
First five pairs maximize coverage in normalized CLIP image embeddings. Later rounds fit a Gaussian process with pairwise logistic likelihood via Laplace approximation. The challenger score rewards uncertainty relative to the predicted favourite. Equal is a half vote, neither skips both. Each matching picture appears once per session, up to 512 candidates. Top picks rank prior winners. CLIP can pick up unrelated cues such as background. This is exploratory, not a validated measure of attraction.

Select **Refine** on a top pick to generate 12 variations on the server. Progress counts completed files after model loading. Comparisons resume automatically with the new batch first. Keep the single server process running. Refreshing reconnects to an active job. Set DUET_DEVICE=cpu before launching for CPU inference. Only one batch runs at a time. Outputs may drift from the reference.

Model terms and limitations apply separately. See https://huggingface.co/stabilityai/sd-turbo and https://huggingface.co/openai/clip-vit-base-patch32 before use. No model weights, user sessions or generated images belong in Git.
