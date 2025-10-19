# Copyright 2023 Matteo Pagliardini, Amirkeivan Mohtashami, Francois Fleuret, Martin Jaggi
# Copyright 2025 Zhoutong Wu, Yuan Zhang, Yiming Dong, Chenheng Zhang, Cong Fang, Kun Yuan, Zhouchen Lin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from . import base
from . import denseformer
from . import resformer
from . import skipv1former
from . import skipkv1former
from . import yoco
from . import cla
from . import skipv1
from . import skipv2former
from . import skip_yoco

MODELS = {
    "denseformer": denseformer.DenseFormer,
    "base": base.GPTBase,
    'resformer': resformer.GPTBase,
    'skipv1former': skipv1former.GPTBase,
    'skipkv1former': skipkv1former.GPTBase,
    'skipv2former': skipv2former.GPTBase,
    'yoco': yoco.GPTBase,
    'cla': cla.GPTBase,
    'skipv1': skipv1.GPTBase,
    'skip_yoco': skip_yoco.GPTBase,
}


def make_model_from_args(args):
    return MODELS[args.model](args)


def registered_models():
    return MODELS.keys()
