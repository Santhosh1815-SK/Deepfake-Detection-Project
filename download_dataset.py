#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import urllib.request
import tempfile
import time
import sys
import json
from tqdm import tqdm
from os.path import join

# URLs and filenames
FILELIST_URL = 'misc/filelist.json'
DEEPFEAKES_DETECTION_URL = 'misc/deepfake_detection_filenames.json'
DEEPFAKES_MODEL_NAMES = ['decoder_A.h5', 'decoder_B.h5', 'encoder.h5']

# Parameters
DATASETS = {
    'original_youtube_videos': 'misc/downloaded_youtube_videos.zip',
    'original_youtube_videos_info': 'misc/downloaded_youtube_videos_info.zip',
    'original': 'original_sequences/youtube',
    'DeepFakeDetection_original': 'original_sequences/actors',
    'Deepfakes': 'manipulated_sequences/Deepfakes',
    'DeepFakeDetection': 'manipulated_sequences/DeepFakeDetection',
    'Face2Face': 'manipulated_sequences/Face2Face',
    'FaceShifter': 'manipulated_sequences/FaceShifter',
    'FaceSwap': 'manipulated_sequences/FaceSwap',
    'NeuralTextures': 'manipulated_sequences/NeuralTextures'
}

ALL_DATASETS = [
    'original',
    'DeepFakeDetection_original',
    'Deepfakes',
    'DeepFakeDetection',
    'Face2Face',
    'FaceShifter',
    'FaceSwap',
    'NeuralTextures'
]

COMPRESSION = ['raw', 'c23', 'c40']
TYPE = ['videos', 'masks', 'models']
SERVERS = ['EU', 'EU2', 'CA']


def parse_args():
    parser = argparse.ArgumentParser(
        description='Download FaceForensics++ dataset'
    )

    parser.add_argument(
        'output_path',
        type=str,
        help='Output directory'
    )

    parser.add_argument(
        '-d',
        '--dataset',
        type=str,
        default='all',
        choices=list(DATASETS.keys()) + ['all']
    )

    parser.add_argument(
        '-c',
        '--compression',
        type=str,
        default='raw',
        choices=COMPRESSION
    )

    parser.add_argument(
        '-t',
        '--type',
        type=str,
        default='videos',
        choices=TYPE
    )

    parser.add_argument(
        '-n',
        '--num_videos',
        type=int,
        default=None
    )

    parser.add_argument(
        '--server',
        type=str,
        default='EU',
        choices=SERVERS
    )

    args = parser.parse_args()

    # Server URLs
    if args.server == 'EU':
        server_url = 'http://canis.vc.in.tum.de:8100/'
    elif args.server == 'EU2':
        server_url = 'http://kaldir.vc.in.tum.de/faceforensics/'
    else:
        server_url = 'http://falas.cmpt.sfu.ca:8100/'

    args.base_url = server_url + 'v3/'
    args.tos_url = server_url + 'webpage/FaceForensics_TOS.pdf'
    args.deepfakes_model_url = (
        server_url +
        'v3/manipulated_sequences/Deepfakes/models/'
    )

    return args


def reporthook(count, block_size, total_size):
    global start_time

    if count == 0:
        start_time = time.time()
        return

    duration = time.time() - start_time
    progress_size = int(count * block_size)

    speed = int(progress_size / (1024 * duration))
    percent = int(count * block_size * 100 / total_size)

    sys.stdout.write(
        "\rProgress: %d%%, %d MB, %d KB/s, %d seconds passed"
        % (
            percent,
            progress_size / (1024 * 1024),
            speed,
            duration
        )
    )

    sys.stdout.flush()


def download_file(url, out_file, report_progress=False):
    out_dir = os.path.dirname(out_file)

    if not os.path.isfile(out_file):
        fh, out_file_tmp = tempfile.mkstemp(dir=out_dir)

        f = os.fdopen(fh, 'w')
        f.close()

        if report_progress:
            urllib.request.urlretrieve(
                url,
                out_file_tmp,
                reporthook=reporthook
            )
        else:
            urllib.request.urlretrieve(url, out_file_tmp)

        os.rename(out_file_tmp, out_file)

    else:
        tqdm.write(
            'WARNING: skipping existing file ' + out_file
        )


def download_files(filenames, base_url, output_path):
    os.makedirs(output_path, exist_ok=True)

    filenames = tqdm(filenames)

    for filename in filenames:
        download_file(
            base_url + filename,
            join(output_path, filename)
        )


def main(args):

    print(
        'By continuing you agree to FaceForensics++ terms:'
    )

    print(args.tos_url)
    input('Press Enter to continue...')

    c_datasets = (
        [args.dataset]
        if args.dataset != 'all'
        else ALL_DATASETS
    )

    c_type = args.type
    c_compression = args.compression
    num_videos = args.num_videos
    output_path = args.output_path

    os.makedirs(output_path, exist_ok=True)

    for dataset in c_datasets:

        dataset_path = DATASETS[dataset]

        print(
            f'Downloading {c_type} of dataset "{dataset_path}"'
        )

        # DeepFakeDetection datasets
        if (
            'DeepFakeDetection' in dataset_path
            or 'actors' in dataset_path
        ):

            filepaths = json.loads(
                urllib.request.urlopen(
                    args.base_url + DEEPFEAKES_DETECTION_URL
                ).read().decode("utf-8")
            )

            if 'actors' in dataset_path:
                filelist = filepaths['actors']
            else:
                filelist = filepaths['DeepFakesDetection']

        # Original dataset
        elif 'original' in dataset_path:

            file_pairs = json.loads(
                urllib.request.urlopen(
                    args.base_url + FILELIST_URL
                ).read().decode("utf-8")
            )

            filelist = []

            for pair in file_pairs:
                filelist += pair

        # Manipulated datasets
        else:

            file_pairs = json.loads(
                urllib.request.urlopen(
                    args.base_url + FILELIST_URL
                ).read().decode("utf-8")
            )

            filelist = []

            for pair in file_pairs:

                filelist.append('_'.join(pair))

                if c_type != 'models':
                    filelist.append(
                        '_'.join(pair[::-1])
                    )

        # Limit videos
        if num_videos is not None and num_videos > 0:

            print(
                f'Downloading first {num_videos} videos'
            )

            filelist = filelist[:num_videos]

        # URLs
        dataset_videos_url = (
            args.base_url +
            '{}/{}/{}/'.format(
                dataset_path,
                c_compression,
                c_type
            )
        )

        # Download videos
        if c_type == 'videos':

            dataset_output_path = join(
                output_path,
                dataset_path,
                c_compression,
                c_type
            )

            print(
                'Output path:',
                dataset_output_path
            )

            filelist = [
                filename + '.mp4'
                for filename in filelist
            ]

            download_files(
                filelist,
                dataset_videos_url,
                dataset_output_path
            )

        # Download masks
        elif c_type == 'masks':

            dataset_output_path = join(
                output_path,
                dataset_path,
                c_type,
                'videos'
            )

            filelist = [
                filename + '.mp4'
                for filename in filelist
            ]

            download_files(
                filelist,
                dataset_videos_url,
                dataset_output_path
            )

        # Download models
        else:

            if dataset != 'Deepfakes':

                print(
                    'Models only available for Deepfakes'
                )

                return

            dataset_output_path = join(
                output_path,
                dataset_path,
                c_type
            )

            for folder in tqdm(filelist):

                folder_base_url = (
                    args.deepfakes_model_url +
                    folder +
                    '/'
                )

                folder_output_path = join(
                    dataset_output_path,
                    folder
                )

                download_files(
                    DEEPFAKES_MODEL_NAMES,
                    folder_base_url,
                    folder_output_path
                )


if __name__ == "__main__":

    args = parse_args()

    main(args)