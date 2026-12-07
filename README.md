An implementation of a sliding window RLNC protocol based on Steinwurf's [PyErasure](https://github.com/steinwurf/pyerasure) module written in Python3.10.

Introduction
============

This repository contains both the original block-based implementation developed by Steinwurf and a custom sliding window one. For the documentation of the original block-based PyErasure implementation, please visit https://pyerasure.pages.dev/1.3.0/.

Main features of this repository:
--------------------
1. Block-based RLNC as provided by Steinwurf (in  folder ``src/pyerasure/block``).
2. An optimized and validated Sliding Window (SW) RLNC implementation of both the Encoder and the Decoder modules using finite sliding windows for storage with minimal computational and memory footprint. We use circular finite buffers to model the sliding windows. This version is included in folder ``src/pyerasure/sw``.

The decoding window management in SW version follows the principles of **EEDM** strategy proposed in our paper titled "Evict Early, Decode Efficiently: Lightweight Decoding Strategies for Low-Delay Sliding Window RLNC" available on [arXiv](https://arxiv.org/pdf/2610.28097). This strategy defines rules for safe packet eviction from the decoding window. 

In folders ``examples/block`` and ``examples/sw`` we provide some simulation scripts to collect results for channels with i.i.d. and bursty Gilbert-Elliott erasures.


Installation & Usage
--------------------

Our implementation has been tested on Python 3.10 version. The following instructions assume that Python3.10 is the only version of Python installed on the machine. In any other case, please replace python3 with python3.10.

1. Clone this repository.
2. At the main directory, build the module with:
      ```
      python3 -m pip install .
      ```
3. Run the ``pyerasure`` examples:
      ```
      python3 examples/path_to_filename
      ```

      Where:
      
      ``path_to_filename`` refers to the path where an example ``.py`` script is located. For example, the subfolders ``block`` or ``sw``.

4.  After every change in the module's core files (located in ``src/`` directory), run step 2. again.


## Block-based Version


In  folder ``src/pyerasure/block``, one can find the existing block-based RLNC implementation. We provide a test file for this version in folder ``examples/block/`` titled ``block_rlnc_example.py``. It supports the transmission of a huge number of packets divided into smaller blocks. To run this file, one needs to execute the following command:

```
python3 examples/block/block_rlnc_example.py --num_symbols=[NUM_SYMBOLS] --symbol_size=[SYMBOL_SIZE] --block_size=[BLOCK_SIZE] --code_rate=[CODE_RATE] --seed=[SEED] --ploss=[PLOSS]
```

Where:

1. __num_symbols__: Total number of transmitted packets
2. __symbol_size__: Packet size in bytes
3. __block_size__: Block size for encoding (g)
4. __code_rate__: The code rate (R) given in fraction form ``k/n``, where ``k`` describes the mumber of source packets before sending repair packets and ``n`` the sum of source and repair packets transmitted per coding cycle.
5. __seed__: Seed value to control randomness.
6. __ploss__: Channel's packet loss probability given as a float in range [0,100].



## SW Version

It is implemented using the classes ``SWEncoder`` and ``SWDecoder``, which can be found at files ``src/pyerasure/sw/swencoder.py`` and ``src/pyerasure/sw/swdecoder.py``, respectively. 

We provide two test files for this version in folder ``examples/sw/`` for bursty losses under a GE channel and i.i.d. losses. The file, titled ``sw_rlnc_ge_channel_opt.py`` and ``sw_rlnc_uniform_channel_opt.py``, respectively, support the transmission of random initial data divided into packets and delivered incrementally to the encoder. The GE test file can be executed using the following command:

```
python3 examples/sw/sw_rlnc_ge_channel_opt.py --num_packets=[NUM_PACKETS] --packet_size=[PACKET_SIZE] --coding_depth=[CODING_DEPTH] --code_rate=[CODE_RATE] --seed=[SEED] --ploss=[PLOSS] --burst_duration=[BURST_DURATION] --pe_g=[PE_G] --pe_b=[PE_B]
```

Where:

1. __num_packets__: Total number of transmitted packets
2. __packet_size__: Packet size in bytes
3. __coding_depth__: Coding depth (d)
4. __code_rate__: The code rate (R) given in fraction form ``k/n``, where ``k`` describes the mumber of source packets before sending repair packets and ``n`` the sum of source and repair packets transmitted per coding cycle.
5. __decoding_depth__: The parameter tuning the decoding window size (dd). This parameter should be at least equal to d to proceed to the simulation. 
6. __seed__: Seed value to control randomness.
7. __ploss__: The average channel loss probability (in range [0,1]).
8. __burst_duration__: Average burst duration (in the BAD state) expressed in packets (integer).
9. __pe_g__: The packet loss probability in GOOD state (in range [0,1]).
10. __pe_b__: The packet loss probability in BAD state (in range [0,1]).

Only arguments ``code_rate``, ``coding_depth`` and ``decoding_depth`` are mandatory; all remaining arguments are optional, as default values are provided. Similar assumptions hold for the uniform scenario, where all arguments besides ``burst_duration``, ``pe_g`` and ``pe_b`` are supported.
