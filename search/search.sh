#!/usr/bin/env bash
source ~/miniconda3/bin/activate baas
cd ~/sakuraloser/search
python -u retrieval_server.py \
  --index_path /irip/liyuetong_2027/retriever/index/e5_Flat.index \
  --corpus_path /irip/liyuetong_2027/retriever/index/wiki-18.jsonl \
  --retriever_name e5 \
  --retriever_model /irip/liyuetong_2027/retriever/model/intfloat-e5-base-v2 \
  --topk 3
