from lib.test.utils import TrackerParams
import copy
import os
import yaml
from lib.test.evaluation.environment import env_settings
from lib.config.gaftrack.config import cfg, update_config_from_file


def parameters(yaml_name: str):
    params = TrackerParams()
    save_dir = env_settings().save_dir
    check_dir = env_settings().check_dir
    # update default config from yaml file
    prj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    yaml_file = os.path.join(prj_dir, 'experiments/gaftrack/%s.yaml' % yaml_name)

    update_config_from_file(yaml_file)

    # secondary override: read GAFM flags directly from yaml to avoid module cache issues
    with open(yaml_file) as f:
        _raw = yaml.safe_load(f)
    if 'MODEL' in _raw and 'GAFM' in _raw['MODEL']:
        for k, v in _raw['MODEL']['GAFM'].items():
            setattr(cfg.MODEL.GAFM, k, v)

    params.cfg = copy.deepcopy(cfg)
    #print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    params.checkpoint = os.path.join(
        check_dir, "train/gaftrack/%s/checkpoints/GAFTrack_ep%04d.pth.tar" %
        (yaml_name, cfg.TEST.EPOCH))

    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params
