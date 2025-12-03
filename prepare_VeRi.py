import os
from shutil import copyfile

def copy_file(s, t):
    for root, dirs, files in os.walk(s):
        for name in files:
            copyfile(root+'/'+name,t+'/'+name)

# You only need to change this line to your dataset download path
download_path = '/data/a1263747981/Datasets/VeRi-776'

if not os.path.isdir(download_path):
    print('please change the download_path')

save_path = download_path + '/image_all'
train_path = download_path + '/image_train'
gallery_path = download_path + '/image_test'
query_path  = download_path + '/image_query'

if os.path.exists(download_path+'/pytorch'):
    os.system('rm -r '+download_path+'/pytorch')

os.makedirs(save_path, exist_ok=True)
copy_file(train_path, save_path)
copy_file(query_path, save_path)
copy_file(gallery_path,  save_path)

#---------------------------------------
#train
os.mkdir(download_path + '/pytorch')                                # train_path = save_path
train_save_path = download_path + '/pytorch/train'                  # train_save_path = download_path + '/pytorch/train_all'
if not os.path.isdir(train_save_path):                              # if not os.path.isdir(train_save_path):
    os.mkdir(train_save_path)                                       #     os.mkdir(train_save_path)
                                                                    # 
    for root, dirs, files in os.walk(train_path, topdown=True):     #     for root, dirs, files in os.walk(train_path, topdown=True):
        for name in files:                                          #         for name in files:
            if not name[-3:]=='jpg':                                #             if not name[-3:]=='jpg':
                continue                                            #                 continue
            ID  = name.split('_')                                   #             ID  = name.split('_')
            src_path = train_path + '/' + name                      #             src_path = train_path + '/' + name
            dst_path = train_save_path + '/v' + ID[0]               #             dst_path = train_save_path + '/v' + ID[0]
            if not os.path.isdir(dst_path):                         #             if not os.path.isdir(dst_path):
                os.mkdir(dst_path)                                  #                 os.mkdir(dst_path)
            copyfile(src_path, dst_path + '/' + name)               #             copyfile(src_path, dst_path + '/' + name)

#---------------------------------------
#query
train_path = query_path
train_save_path = download_path + '/pytorch/query'
if not os.path.isdir(train_save_path):
    os.mkdir(train_save_path)

    for root, dirs, files in os.walk(train_path, topdown=True):
        for name in files:
            if not name[-3:]=='jpg':
                continue
            ID  = name.split('_')
            src_path = train_path + '/' + name
            dst_path = train_save_path + '/v' + ID[0]
            if not os.path.isdir(dst_path):
                os.mkdir(dst_path)
            copyfile(src_path, dst_path + '/' + name)

#---------------------------------------
#gallery
train_path = gallery_path
train_save_path = download_path + '/pytorch/gallery'
test_query_path = download_path+'/pytorch/query'
if not os.path.isdir(train_save_path):
    os.mkdir(train_save_path)

    for root, dirs, files in os.walk(train_path, topdown=True):
        for name in files:
            if not name[-3:]=='jpg':
                continue
            ID  = name.split('_')
            src_path = train_path + '/' + name
            dst_path = train_save_path + '/v' + ID[0]
            if not os.path.isdir(dst_path):
                os.mkdir(dst_path)
            if os.path.exists(test_query_path+'/v' + ID[0]+'/'+name):
                print(f"query {name} in gallery")
                # avoid query in gallery, which is fucked ...
                continue
            copyfile(src_path, dst_path + '/' + name)

#---------------------------------------
#train_all
train_path = save_path
train_save_path = download_path + '/pytorch/train_all'
if not os.path.isdir(train_save_path):
    os.mkdir(train_save_path)

    for root, dirs, files in os.walk(train_path, topdown=True):
        for name in files:
            if not name[-3:]=='jpg':
                continue
            ID  = name.split('_')
            src_path = train_path + '/' + name
            dst_path = train_save_path + '/v' + ID[0]
            if not os.path.isdir(dst_path):
                os.mkdir(dst_path)
            copyfile(src_path, dst_path + '/' + name)

#train_veri_path =  './data/pytorch/train+veri'
#original_train_save_path = './data/pytorch/train'
#if not os.path.isdir(train_veri_path):
#    os.system('rsync -r %s/ %s/'%(os.path.abspath(train_save_path) , os.path.abspath(train_veri_path) ) )
#    os.system('rsync -r %s/ %s/'%(os.path.abspath(original_train_save_path) , os.path.abspath(train_veri_path) ) )

train_path = download_path + '/image_all'
train_save_path = download_path + '/pytorch/train'
val_save_path = download_path + '/pytorch/val'
# if not os.path.isdir(train_save_path):
os.makedirs(train_save_path, exist_ok=True)
os.makedirs(val_save_path, exist_ok=True)

for root, dirs, files in os.walk(train_path, topdown=True):
    for name in files:
        if not name[-3:]=='jpg':
            continue
        ID  = name.split('_')
        src_path = train_path + '/' + name
        dst_path = train_save_path + '/v' + ID[0]
        if not os.path.exists(dst_path):  # if image not in train
            continue
        dst_path = val_save_path + '/' + ID[0]  #first image is used as val image
        if os.path.exists(dst_path):
            continue
        os.mkdir(dst_path)
        copyfile(src_path, dst_path + '/' + name)