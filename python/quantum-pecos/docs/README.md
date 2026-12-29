# Where is the Documentation?

To view the documentation open: [_build/html/index.html](./_build/html/index.html)

## Building the Docs

The documentation tools need Python 3.13 or newer. Create and activate a virtual
environment with that version. Then install `quantum-pecos` and the tools from
this folder:

    uv pip install ..
    uv pip install -r requirements.txt

To build the documentation run the following from this folder:

    make clean && make html
