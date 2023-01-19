import glob
import io
import json
import os.path
import sys
import time
from collections import namedtuple
from contextlib import nullcontext, redirect_stdout, redirect_stderr, suppress
from itertools import chain, repeat
from multiprocessing import Pool
from numbers import Number
from pathlib import Path, PurePath
from types import SimpleNamespace

import PIL.Image as Image
import numpy as np
from einops import rearrange
from scipy.spatial import ConvexHull
from tqdm import tqdm

from Additive_mixing_layers_extraction import Hull_Simplification_determined_version, \
    Get_ASAP_weights_using_Tan_2016_triangulation_and_then_barycentric_coordinates, \
    recover_ASAP_weights_using_scipy_delaunay


def save_weights(img, palette_rgb, mixing_weights, output_prefix=None):
    mixing_weights = mixing_weights.reshape((img.shape[0], img.shape[1], -1)).clip(0, 1)
    temp = (mixing_weights.reshape((img.shape[0], img.shape[1], -1, 1)) * palette_rgb.reshape((1, 1, -1, 3))).sum(
        axis=2)
    img_diff = temp * 255 - img * 255
    diff = np.square(img_diff.reshape((-1, 3))).sum(axis=-1)
    rmse = np.sqrt(diff.sum() / diff.shape[0])

    if output_prefix is not None:
        print('max diff: ', np.sqrt(diff).max())
        print('median diff', np.median(np.sqrt(diff)))
        print('RMSE: ', np.sqrt(diff.sum() / diff.shape[0]))

        for i in range(mixing_weights.shape[-1]):
            mixing_weights_map_filename = output_prefix + "-palette_size-" + str(
                len(palette_rgb)) + "-mixing_weights-%02d.png" % i
            Image.fromarray((mixing_weights[:, :, i] * 255).round().clip(0, 255).astype(np.uint8)).save(
                mixing_weights_map_filename)
    return rmse, temp


def get_bigger_palette_to_show(palette):
    ##### palette shape is M*3
    c = 50
    palette2 = np.ones((1 * c, len(palette) * c, 3))
    for i in range(len(palette)):
        palette2[:, i * c:i * c + c, :] = palette[i, :].reshape((1, 1, -1))
    return palette2


def decompose_palette(filepath, postfix=''):
    prefix, _ = os.path.splitext(filepath)
    img = np.asfarray(Image.open(filepath).convert('RGB')) / 255.0

    start = time.time()
    try:
        palette_rgb = Hull_Simplification_determined_version(img, f"{prefix}-convexhull_vertices-{postfix}")
    except Exception as e:
        palette_rgb = Hull_Simplification_determined_version(img, f"{prefix}-convexhull_vertices-{postfix}",
                                                             option='all_pixel_colors', error_thres=1. / 255.)
    end = time.time()
    print("palette extraction time: ", end - start)
    yield from repeat(palette_rgb)


def match_palette(rgbs, palette_rgb):
    dist = np.linalg.norm(rearrange(rgbs, 'N C -> N 1 C') - rearrange(palette_rgb, 'P C -> 1 P C'), axis=-1)
    return np.argmin(dist, axis=-1)


class RecolorTan:
    def __init__(self, prefix: str | os.PathLike):
        self.prefix = os.fspath(prefix)
        with Path(prefix).joinpath('summary.json').open('r') as f:
            self.summary = json.load(f)
        print(self.summary)
        self.edits = {edit_desc['name']: np.asarray(edit_desc['palette']) for edit_desc in self.summary['edits']}
        assert self.edits
        self.palette_prior = np.asarray(self.summary['palette_prior'])
        self.palette_rgb = None

    def _edit_spec(self, *args):
        return self, *args

    def build_palette(self, use_prior=True):
        if use_prior:
            self.palette_rgb = self.palette_prior
        return self

    def gen_edit_desc(self, split='render_path', pattern='rgb_*.png', expand_edit=None):
        if expand_edit is None:
            expand_edit = self.palette_rgb is not None
        for filepath in glob.iglob(os.path.join(self.prefix, split, pattern)):
            if expand_edit:
                for edit_name in self.edits:
                    yield self._edit_spec(filepath, edit_name, split)
            else:
                yield self._edit_spec(filepath, None, split)

    def recolor(self, filepath, edit_name, exp_name, palette_rgb):
        prefix = os.path.join(self.prefix, f'out_{exp_name}', edit_name)
        if not os.path.exists(prefix):
            os.makedirs(prefix, exist_ok=True)
        tail, _ = os.path.splitext(os.path.basename(filepath))
        prefix = os.path.join(prefix, tail)
        output_prefix = f'{prefix}-RGBXY_RGB_black_star_ASAP'
        output_file = f'{output_prefix}-recolor-{edit_name}.png'
        convexhull_file = f"{prefix}-convexhull_vertices.png"
        exp_string = f'{PurePath(self.prefix).stem}_{tail}_{edit_name}'
        if os.path.exists(output_file):
            return exp_string, 'File existed. Skipped.'

        img = np.asfarray(Image.open(filepath).convert('RGB')) / 255.0
        arr = img.copy()
        X, Y = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        XY = np.dstack((X * 1.0 / img.shape[0], Y * 1.0 / img.shape[1]))
        data = np.dstack((img, XY))
        print(len(data.reshape((-1, 5))))

        palette_rgb = next(palette_rgb)
        M = len(palette_rgb)
        print("palette size: ", M)
        palette_img = get_bigger_palette_to_show(palette_rgb)
        Image.fromarray((palette_img * 255).round().astype(np.uint8)).save(convexhull_file)

        ######### for RGBXY RGB black star triangulation.
        start = time.time()
        data_hull = ConvexHull(data.reshape((-1, 5)))
        start2 = time.time()
        print("convexhull on 5D time: ", start2 - start)
        mixing_weights_1 = Get_ASAP_weights_using_Tan_2016_triangulation_and_then_barycentric_coordinates(
            img.reshape((-1, 3))[data_hull.vertices].reshape((-1, 1, 3)), palette_rgb, None, order=0)
        mixing_weights_2 = recover_ASAP_weights_using_scipy_delaunay(
            data_hull.points[data_hull.vertices], data_hull.points, option=3)

        mixing_weights = mixing_weights_2.dot(mixing_weights_1.reshape((-1, M)))

        end = time.time()
        print("total time: ", end - start)

        mixing_weights = mixing_weights.reshape((img.shape[0], img.shape[1], -1)).clip(0, 1)
        RMSE, _ = save_weights(arr, palette_rgb, mixing_weights, output_prefix)

        if self.palette_rgb is None:
            idx = match_palette(self.palette_prior, palette_rgb)
            target_palette = palette_rgb.copy()
            target_palette[idx] = self.edits[edit_name]
        else:
            target_palette = self.edits[edit_name]

        _, RECOLOR = save_weights(arr, target_palette, mixing_weights, None)
        Image.fromarray((RECOLOR * 255).round().clip(0, 255).astype(np.uint8)).save(output_file)
        return exp_string, RMSE

    def __call__(self, filepath, edit_name, exp_name):
        plt_string = f'{exp_name}_{edit_name}' if edit_name else exp_name
        palette_rgb = decompose_palette(filepath, plt_string) if self.palette_rgb is None else repeat(self.palette_rgb)
        if edit_name is not None:
            return self.recolor(filepath, edit_name, exp_name, palette_rgb)
        else:
            exp_string = f'{PurePath(self.prefix).stem}_{PurePath(filepath).stem}'
            RMSEs = []
            with io.StringIO() as f:
                for edit_name in self.edits:
                    k, v = self.recolor(filepath, edit_name, exp_name, palette_rgb)
                    if isinstance(v, Number):
                        RMSEs.append(v)
                    else:
                        print(k, v, file=f)
                msg = f.getvalue()
            if not msg:
                msg = sum(RMSEs) / len(RMSEs)
            return exp_string, msg


class UnpackDesc:
    def __init__(self, supress=False):
        self.exceptions = (Exception,) if supress else (Warning,)

    def __call__(self, desc):
        f, *args = desc
        with io.StringIO() as msg:
            with redirect_stdout(msg), redirect_stderr(msg), suppress(*self.exceptions):
                return f(*args)
            return msg.getvalue(), args


def main(base_dir, parallel=True):
    import Additive_mixing_layers_extraction
    Additive_mixing_layers_extraction.DEMO = True
    edit_subset = ('_lego_plt_ab_learnpltinitr_plt11_gl0_gsps',
                   '_lifestyle_plt_ab_learnpltinitr',
                   '_peppers_plt_ab_learnpltinitr_gtv',
                   '_robot_plt_ab_learnpltinitr_gsps_gl0_plt2',
                   '_stove_plt_ab_learnpltinitr_gl0_gtv',
                   '_playground_plt_ab_learnpltinitr_gl0_gtv',
                   '_truck_plt_ab_learnpltinitr_gl0',
                   )
    *filepaths, = chain.from_iterable(
        chain(
            tan.gen_edit_desc('render_path'),
            tan.gen_edit_desc('render_test'),
            tan.gen_edit_desc('render_author', pattern='*.png'),
        ) for path in os.scandir(base_dir) if path.is_dir() and path.name.startswith('_') and (
                not edit_subset or any(path.name.endswith(a) for a in edit_subset)
        ) and (
            tan := RecolorTan(path).build_palette(use_prior=False)
        )
    )
    # filterset = {'102'}
    # filepaths = [a for a in filepaths if PurePath(a[1]).stem in filterset]
    with Pool() if parallel else nullcontext(SimpleNamespace(imap_unordered=map)) as p:
        pbar = tqdm(p.imap_unordered(UnpackDesc(supress=parallel), filepaths), total=len(filepaths))
        for filepath, RMSE in pbar:
            if isinstance(RMSE, Number):
                pbar.set_description(f'{filepath} RMSE: {RMSE:.4f}')
            else:
                print(RMSE, 'failed with:', filepath, file=sys.stderr)


if __name__ == '__main__':
    main('/media/wenri/writable/pc90084.cse.cuhk.edu.hk:8000/data/palette-tensorf/logs')
