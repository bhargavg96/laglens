"""Pinned model inputs for the two Mixture-of-Experts QLoRA pilots.

Each entry in weights uses the exact size and SHA-256 from the Hugging Face
LFS pointer at the specified commit. Metadata digests are 40-character Git
blob IDs or 64-character LFS SHA-256s. The BF16 Qwen source is quantized
locally. The 20B source already stores double-quantized NF4 linear layers.
"""


def _spec(repo, revision, metadata, shards):
    weights = {name: {"bytes": size, "sha256": digest} for name, size, digest in shards}
    return dict(repo=repo, revision=revision, metadata=metadata, weights=weights,
                files=[*metadata, *weights], bytes=sum(w["bytes"] for w in weights.values()))


MOE = {
    "20B": _spec(
        repo="unsloth/gpt-oss-20b-unsloth-bnb-4bit",
        revision="4e0b9dea13d69ffbe5b848cd5c9b01a32e85dd74",
        metadata={
            "config.json": "2482d03ee81a60c052960215ab5de221c9c2d40e",
            "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
            "tokenizer_config.json": "12f08386b9c973b69b478931318956c813d3b404",
            "model.safetensors.index.json": "2a5f483cf08caec5a97a8bedda92dd805b59d8ba",
            "special_tokens_map.json": "6fba18753f4d09dbb8fcdf1482daff36b963d639",
        },
        shards=[
            ("model-00001-of-00004.safetensors", 3_998_751_275,
             "f229f4364b1f2cfa7df0ced4d22777145d3d552f95512f98b20493ea094e8b89"),
            ("model-00002-of-00004.safetensors", 3_996_690_997,
             "2b75ef14502b54c47cad18bb6c2f96e919991ba994a3331799e38891ac290a30"),
            ("model-00003-of-00004.safetensors", 3_372_033_380,
             "76cc7c3bf1cd287a8a7cea77e00eb45ce6d6a0fbc7084d29a347eed0b398af90"),
            ("model-00004-of-00004.safetensors", 1_158_267_008,
             "31709e4bd1403df4437091d952e2ec837efbbfc06337b4b2b6c6875491e0e7bc"),
        ],
    ),
    "35B": _spec(
        repo="Qwen/Qwen3.6-35B-A3B",
        revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        metadata={
            "config.json": "9c2aacf8e27267fadb4f6bf8209e7f3c26f5dd66",
            "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            "tokenizer_config.json": "189a6d97a891b48ec3008ad6e02b50836373b285",
            "model.safetensors.index.json": "bcdd53f055581197d686394d21f43251d800b7ab",
        },
        shards=[
            ("model-00001-of-00026.safetensors", 3_996_199_712,
             "adee7bcb930aed22e0677e58d4873b48dadb1ed8001cb5c6a0487286eadb3478"),
            ("model-00002-of-00026.safetensors", 1_284_907_696,
             "88f2dfd2b9e73e4b70be533dbf61bcfa3c9a0003758900fcbc9d9b96f5751d4b"),
            ("model-00003-of-00026.safetensors", 3_357_898_360,
             "8f7d72178d3f4431864978e5bcfa4c6cb1c204bc00590644d90bb19d6d522eeb"),
            ("model-00004-of-00026.safetensors", 3_370_808_712,
             "12d7db38689ba3c8af74b23ef8523eca41e0cd95db870583d0663a3ee8a6bd60"),
            ("model-00005-of-00026.safetensors", 3_357_898_360,
             "a836047305d0f7a7b50f0815d09d5c03ec03d59ec2c763fcdc4bf7e9936bf902"),
            ("model-00006-of-00026.safetensors", 3_959_424_904,
             "c9080d718e9c5f9e337443225aa417d4c24d00ae7995d76ee3f1cc296b557d15"),
            ("model-00007-of-00026.safetensors", 1_096_788_232,
             "e8c05e23131b1dd45a455ec38cfac7db14667358268623c3938d00cf3e959a68"),
            ("model-00008-of-00026.safetensors", 3_946_842_008,
             "4b6a6d495053089f4a80e7cbc82e848fba44e2c0c60122233d8fdff79fa7b296"),
            ("model-00009-of-00026.safetensors", 1_096_460_848,
             "a31a954bb72d1c714e751bf0aabf2ff533f5a509693ebf7dd22ad6e90be46f67"),
            ("model-00010-of-00026.safetensors", 3_946_841_992,
             "246560e66570fe746653b8443e245dc334c9b8b831ea43d2d9f1b7d98623994e"),
            ("model-00011-of-00026.safetensors", 1_096_460_752,
             "7180392817fe3ecb3a27a1da43b7ff22c1a94806bac49975f9f122c3126df675"),
            ("model-00012-of-00026.safetensors", 3_409_971_080,
             "043fb525f6625c2f2acb75e65a9959ee3fa7b6e3fdd2034b5cfe1859b01d3cfb"),
            ("model-00013-of-00026.safetensors", 1_633_331_664,
             "33a20fb20a21379bf43c84a43105f9c0cc35bd50d740b1c302dcbe4b700f5425"),
            ("model-00014-of-00026.safetensors", 3_422_553_872,
             "be823e33c5cb6120ad3769d081f34a2449dc2358041fca7c29d636c1ba19130d"),
            ("model-00015-of-00026.safetensors", 1_633_659_224,
             "a89d547c6f9d0b535ee5ea2f2478f163089539f3f0dd330cb23d278a19d76123"),
            ("model-00016-of-00026.safetensors", 3_946_842_136,
             "69fc3ae0316482288afdcdd0b9eb7d626703ae26f7567e89aa3fc8d1ffd4ff5b"),
            ("model-00017-of-00026.safetensors", 1_096_460_608,
             "e356e3943cf3852b76bb8992e674f3256013e27d54b78e8250514151cdc29637"),
            ("model-00018-of-00026.safetensors", 3_946_841_992,
             "9e5e63fd1cc7d6848330c1fa363dfcb661bbc2ac87e672d0e28b71c9cb7f3c7f"),
            ("model-00019-of-00026.safetensors", 1_096_460_808,
             "708644ad34f1de727bf484f396944d8ec628645d52c183e9a992e65671685e21"),
            ("model-00020-of-00026.safetensors", 3_409_971_072,
             "ca083a1d1aa64f8e8a785998f543a43374f13436dc85d396eee4e72c7a84e1ae"),
            ("model-00021-of-00026.safetensors", 1_633_331_744,
             "ada4ae48f3d48fe01b4c53f2f82bce25e798a9631fd33959c881156fef2ccbce"),
            ("model-00022-of-00026.safetensors", 3_370_808_752,
             "def207fb42d7db31efb512755557763c23233c6e4d4c433027cb5102a7bce2f7"),
            ("model-00023-of-00026.safetensors", 3_357_898_392,
             "864d52ca7768a36f514069222e8de8626264ae124097ba8fcce5b5da2c6e2ed7"),
            ("model-00024-of-00026.safetensors", 3_370_808_752,
             "391acd27420cdce5935ff18152423c70620d19dac3c39a5ef1a81d369f82d737"),
            ("model-00025-of-00026.safetensors", 3_832_888_256,
             "778e7f76602f05042b69ba7f3ec91f1fdffef390540b16074041c258fb81d154"),
            ("model-00026-of-00026.safetensors", 2_231_416_848,
             "1a97404220077ed3d4182e10385b152004cab608377f50cec9f54a6b8d28b613"),
        ],
    ),
}
