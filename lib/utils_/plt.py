import matplotlib.pyplot as plt

def setup_matplotlib():
    try:
        from IPython import get_ipython
        ipython = get_ipython()
        if ipython is not None:
            # Enable inline plotting in IPython/REPL
            ipython.run_line_magic("matplotlib", "inline")
    except (ImportError, AttributeError):
        pass  # Not in IPython, do nothing
    plt.ioff()  # Turn off interactive mode for terminal use
    return plt

# Call the function to set up matplotlib
plt = setup_matplotlib()
