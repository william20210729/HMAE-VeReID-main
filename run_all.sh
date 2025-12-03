# default model
device=0

CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-wild/pytorch --name zhma
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-776/pytorch --name zhma --variant att
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-776/pytorch --name zhma_avg --variant avg
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-776/pytorch --name zhma_wo_glob --variant wo_glob
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-776/pytorch --name zhma_wo_loc --variant wo_loc

CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-wild/pytorch --name zhma_avg --variant avg
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-wild/pytorch --name zhma_wo_glob --variant wo_glob
CUDA_VISIBLE_DEVICES=$device python train.py --use_hma --data_dir ~/Datasets/VeRi-wild/pytorch --name zhma_wo_loc --variant wo_loc
