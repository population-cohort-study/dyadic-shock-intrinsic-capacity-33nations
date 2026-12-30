"""Shared native-text figure export. All caches stay within the study workspace."""
from pathlib import Path
import os, sys, io, json, struct
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
os.environ['MPLCONFIGDIR'] = str(ROOT / 'src/.mpl')
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageCms

NAVY, BLUE, RED, TEAL, ORANGE, GREY = '#1F4E78', '#2A6F97', '#D1495B', '#2A9D8F', '#E07A5F', '#6C757D'
font_manager.findfont('Arial', fallback_to_default=False)
mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 8.5, 'axes.labelsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
    'axes.edgecolor': '#415464', 'text.color': '#192C3D', 'axes.labelcolor': '#192C3D',
    'xtick.color': '#253A49', 'ytick.color': '#253A49', 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'xtick.major.width': .7, 'ytick.major.width': .7, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'legend.fontsize': 8, 'legend.frameon': False, 'legend.handlelength': 1.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'pdf.use14corefonts': False, 'axes.unicode_minus': True,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial',
    'figure.dpi': 120,
})


def label(ax, letter, x=-.2, y=1.06):
    return ax.text(x, y, letter, fontsize=11.5, fontweight='bold', ha='left', va='bottom',
                   transform=ax.transAxes, clip_on=False, color='#101820')


def save(fig, name):
    directory = ROOT / 'figures'
    directory.mkdir(exist_ok=True)
    fig.canvas.draw()
    margin = {'Figure_2': .066, 'Figure_5': .066, 'Extended_Data_Fig_4': .092}.get(name, .12)
    kw = {'facecolor': '#FFFFFF', 'bbox_inches': 'tight', 'pad_inches': margin}
    fig.savefig(directory / (name + '.pdf'), format='pdf',
                metadata={'CreationDate': None, 'ModDate': None}, **kw)
    stream = io.BytesIO()
    fig.savefig(stream, format='png', dpi=400, **kw)
    stream.seek(0)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    profile = profile[:24] + struct.pack('>6H', 2026, 12, 28, 0, 0, 0) + profile[36:84] + bytes(16) + profile[100:]
    with Image.open(stream) as image:
        image.convert('RGB').save(directory / (name + '.jpg'), quality=95, subsampling=0,
                                  dpi=(400, 400), icc_profile=profile, optimize=True)
    plt.close(fig)
