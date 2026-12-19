"""The local CovKG mirror: download the Turtle dumps, load them into pyoxigraph, check, probe.

    python -m mirror.build              load what is downloaded, check against the paper, probe
    python -m mirror.build --download   fetch missing dumps first (resumable)
"""
