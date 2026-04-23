#!/bin/bash

TITLE="test"
EPOCHS=1000
BATCH_SIZE=4
IMAGE_SIZE=64
INPUT_SIZE=20
LAMB=0.2
UPDATE_WEIGHT=100
TEST_EPOCHS=100
DATASET_PATH="./data"
DEVICE="cuda:0"
LR=1e-5

SUBDATAS=("airport-1" "airport-3" "beach-1" "urban-4")

for SUBDATA in "${SUBDATAS[@]}"; do
    if [ "$SUBDATA" = "WHU" ]; then
        DATASET="WHU"
        SUBDATANAME=""
    else
        DATASET="ABU"
        SUBDATANAME="$SUBDATA"
    fi
    
    echo "=========================================================="
    echo "Start training: Dataset=$DATASET, Subdata=$SUBDATANAME"
    echo "=========================================================="
    
    python main.py \
        --title "$TITLE" \
        --dataset "$DATASET" \
        --subdata "$SUBDATANAME" \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --image_size $IMAGE_SIZE \
        --input_size $INPUT_SIZE \
        --lamb $LAMB \
        --update_weight $UPDATE_WEIGHT \
        --test_epochs $TEST_EPOCHS \
        --dataset_path "$DATASET_PATH" \
        --device "$DEVICE" \
        --lr $LR
done