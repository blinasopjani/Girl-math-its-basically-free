"""Run the project from the command line, on any OS.

    python -m girlmath all        generate data, run the pipeline, train the model
    python -m girlmath generate   only generate synthetic data
    python -m girlmath pipeline   only run the ETL pipeline
    python -m girlmath train      only train and evaluate the model
    python -m girlmath serve      open the web app at http://localhost:8000
"""
import sys

from girlmath import generate, pipeline, train


def serve(port: int = 8000) -> None:
    import functools
    import http.server

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory="web")
    print(f"Girl Math is running at http://localhost:{port}  (Ctrl+C to stop)")
    http.server.ThreadingHTTPServer(("", port), handler).serve_forever()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    sys.argv = sys.argv[:1]  # the steps parse their own default arguments
    steps = {"generate": [generate.main], "pipeline": [pipeline.main], "train": [train.main],
             "all": [generate.main, pipeline.main, train.main]}
    if cmd == "serve":
        serve()
    elif cmd in steps:
        for step in steps[cmd]:
            step()
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
