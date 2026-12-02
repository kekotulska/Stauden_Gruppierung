from pathlib import Path
from functools import partial

import matplotlib.animation as animation
import matplotlib.pyplot as plt


from .fileio import ensure_dir

from tqdm.notebook import tqdm


def animate(func,
            values,
            path,
            fps=20,
            dpi=300,
            bitrate=1800,
            figsize=(8, 6),
            func_kwargs={},
            subplots_kwargs={},
            repeat=True):
    """
    Create an animated gif from a function that generates a plot.

    The functor must have the signature:
        def func(i, value, fig, ax, **kwargs):
            pass
    """
    if path is not None:
        path = Path(path)
        ensure_dir(path.parent)
    
    values = list(values)
    n_frames = len(values)
    progress = tqdm(total=n_frames,
                    desc="Creating animation...")
    subplots_kwargs.setdefault("figsize", figsize)
    subplots_kwargs.setdefault("dpi", dpi)
    fig, ax = plt.subplots(**subplots_kwargs)

    def plot_frame(i, fig, ax):
        progress.update(1)
        func(i=i, value=values[i], fig=fig, ax=ax, **func_kwargs)
        if i>=len(values)-1:
            progress.update(1)
            progress.set_description("Saving animation...")
        return ax

    ani = animation.FuncAnimation(fig, 
                                  func=partial(plot_frame, fig=fig, ax=ax), 
                                  repeat=repeat,
                                  frames=len(values),
                                  interval=1/fps*1000,)
    if path is not None:
        if path.suffix.lower() in (".mpeg", ".mp4"):
            writer = animation.FFMpegWriter(fps=fps, 
                                            bitrate=bitrate,
                                            metadata=dict(artist="juch"))
        else:
            
            # To save the animation using Pillow as a gif (or other)
            writer = animation.PillowWriter(fps=fps,
                                            bitrate=bitrate,
                                            metadata=dict(artist="juch"))
            
        
        ani.save(path, writer=writer, dpi=dpi)
    else:
        pass
    
    progress.close()
    plt.close(fig)