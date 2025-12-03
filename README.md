
创建Conda环境：
```
conda env create -f env.yaml
conda activate HMA-VeReID
```

需要将数据集放置在`~/Datasets`目录下，期望的数据集目录结构是：
```
VeRi-776:
    - image_train
    - image_test
    - image_query

VeRi-wild:
    - images
        - all_images
            - *.rar文件解压结果
    - train_test_split
    - final_test
```

然后运行`prepare_VeRi.py`和`prepare_VeRi_Wild.py`进行数据集预处理

输入以下指令运行训练测试
```
python train.py --data_dir ~/Datasets/VeRi-wild/pytorch --name res50 
python train.py --data_dir ~/Datasets/VeRi-wild/pytorch --name vit --use_vit 
python train.py --data_dir ~/Datasets/VeRi-wild/pytorch --name swinv2 --use_swinv2
python train.py --data_dir ~/Datasets/VeRi-wild/pytorch --name hma --use_hma
```