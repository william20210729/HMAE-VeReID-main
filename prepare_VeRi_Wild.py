r"""
VERI-Wild 数据集是从一个大型闭路电视监控系统中跨越一个月（30×24h）捕获的，
该系统由 174 个摄像机组成，分布在一个面积超过 200 平方公里的大型市区。
在数据清理和注释之后，该数据集包含 40671 辆车的 416314 张车辆照片。
此数据集的差异化体现于时间跨度所带来的照明、天气变化等，可用于目标检测等领域的研究
"""
import os
from pathlib import Path
from csv import DictReader
from shutil import copyfile
from tqdm import tqdm
from argparse import ArgumentParser


parser = ArgumentParser()
parser.add_argument('--test_num', type=int, default=3000, help='test split 3000, 10000, -1 for final')
parser.add_argument('-y', '--yes', action='store_true', help='yes to remove the old dataset')
parser.add_argument('-st', '--skip-train', action='store_true', help='skip train & valid process')
args = parser.parse_args()

download_path = Path.home().resolve()/'Datasets'/'VeRi-wild'
save_path = download_path/'pytorch'
all_images_path = download_path/'images'/'all_images'  # unrar images into this directory
splits_path = download_path/'train_test_split'

fv = open(download_path/'train_test_split'/'vehicle_info.txt', encoding='utf-8')
vehicle_info = DictReader(fv, delimiter=';')

imageid2camera_id = {}
for line in vehicle_info:
    id_and_image = line['id/image']
    v_id, image = id_and_image.split('/') 
    # NOTE: don't turn into int, which would lose '00...'
    camera_id = line['Camera ID']
    assert image not in imageid2camera_id, f"fucked {image} already has camera id"\
                                           f" {imageid2camera_id[image]}"
    imageid2camera_id[image] = camera_id
fv.close()

r"""
Output style like:
train:
    v$train_car_id/$train_car_id_$camera_id_$image_id_$???.jpg
val:
gallery:
query:
"""
if save_path.exists():
    y_or_n = input(f"{save_path.__str__()} exits, comfirm to remove? y/[n]")
    y_or_n = y_or_n.strip()
    if not y_or_n.startswith('y'):
        print("Exit")
        exit()
os.system(f'rm -r {save_path.__str__()}')
save_path.mkdir()


test_num = args.test_num
if test_num != -1:
    query_path = splits_path/f'test_{test_num}_query.txt'
    gallery_path = splits_path/f'test_{test_num}.txt'

    # ---- query -------------
    query_save_path = save_path/'query'
    query_save_path.mkdir()
    with open() as fp:
        for test_target in tqdm(fp.readlines(), 'query'):
            test_target = test_target.strip()
            car_id, image_id = test_target.split('/')
            src_image_path = all_images_path/(test_target+'.jpg')
            assert src_image_path.exists(), f"{src_image_path} doesn't exsit"
            target_query_save_dir = query_save_path/('v'+car_id)
            camera_id = imageid2camera_id[image_id]
            file_name = f"{car_id}_c{camera_id}_{image_id}.jpg"
            target_query_save_dir.mkdir(exist_ok=True)
            copyfile(src_image_path, target_query_save_dir/file_name)

    # ---- gallery ------------
    gallery_save_path = save_path/'gallery'
    gallery_save_path.mkdir()
    with open(splits_path/f'test_{test_num}_3000.txt') as fp:
        for gallery_target in tqdm(fp.readlines(), 'gallery'):
            gallery_target = gallery_target.strip()
            car_id, image_id = gallery_target.split('/')
            src_image_path = all_images_path/(gallery_target+'.jpg')
            assert src_image_path.exists(), f"{src_image_path} doesn't exsit"
            target_gallery_save_dir = gallery_save_path/('v'+car_id)
            camera_id = imageid2camera_id[image_id]
            file_name = f"{car_id}_c{camera_id}_{image_id}.jpg"
            target_gallery_save_dir.mkdir(exist_ok=True)
            copyfile(src_image_path, target_gallery_save_dir/file_name)
else:
    assert False, "TODO: support final test parse"

# ---- train & valid ------------
if args.skip_train:
    print("Skip train & valid")
    exit()
train_save_path = save_path/'train'
val_save_path = save_path/'val'
train_save_path.mkdir()
val_save_path.mkdir()
with open(download_path/'train_test_split'/'train_list.txt') as fp:
    for train_target in tqdm(fp.readlines(), 'train'):  # 'car_id/image_id'
        train_target = train_target.strip()
        car_id, image_id = train_target.split('/')
        src_image_path = all_images_path/(train_target+'.jpg')
        assert src_image_path.exists(), f"{src_image_path} doesn't exsit"
        target_train_save_dir = train_save_path/('v'+car_id)
        camera_id = imageid2camera_id[image_id]
        file_name = f"{car_id}_c{camera_id}_{image_id}.jpg"
        if target_train_save_dir.exists():
            # val exsits, copy to train
            target_train_save_file = target_train_save_dir/file_name
            copyfile(src_image_path, target_train_save_file)
        else: # create val and train, copy to val
            target_val_save_dir = val_save_path/('v'+car_id)
            target_val_save_dir.mkdir()
            target_train_save_dir.mkdir()
            target_val_save_file = target_val_save_dir/file_name
            copyfile(src_image_path, target_val_save_file)