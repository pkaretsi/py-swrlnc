#!/usr/bin/env python
# encoding: utf-8

# License for Commercial Usage
# Distributed under the "PYERASURE EVALUATION LICENSE 1.3"
# Licensees holding a valid commercial license may use this project in
# accordance with the standard license agreement terms provided with the
# Software (see accompanying file LICENSE.rst or
# https://www.steinwurf.com/license), unless otherwise different terms and
# conditions are agreed in writing between Licensee and Steinwurf ApS in which
# case the license will be regulated by that separate written agreement.
#
# License for Non-Commercial Usage
# Distributed under the "PYERASURE RESEARCH LICENSE 1.2"
# Licensees holding a valid research license may use this project in accordance
# with the license agreement terms provided with the Software
# See accompanying file LICENSE.rst or https://www.steinwurf.com/license

import os
import random
import argparse
import math
import time

import pyerasure.block as pyblock
import pyerasure.finite_field
import pyerasure.block.generator as pygenerator


def main():
    """
    Simple example showing how to encode and decode blocks of memory using an
    RLNC code.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument("--num_symbols", help="Total number of transmitted symbols")
    parser.add_argument("--symbol_size", help="Symbol size in bytes")
    parser.add_argument("--seed", help="Seed to control randomness")
    parser.add_argument("--ploss", help="Channel's packet loss probability")
    parser.add_argument("--block_size", help="Block (generation) size")
    parser.add_argument("--code_rate", help="Ratio of source to total transmitted packets in form k/n")

    args = parser.parse_args()

    symbols = int(args.num_symbols)
    symbol_bytes = int(args.symbol_size)
    seed = int(args.seed)
    loss_probability = float(args.ploss)
    block_size = int(args.block_size)
    try:
        source_k, source_plus_repair = map(int, args.code_rate.split('/'))
        if source_plus_repair - source_k < 0:
            raise ValueError("Code Rate should be in range [0,1]. Please insert appropriate values.")
        repair_n = source_plus_repair - source_k
    except ValueError:
        raise ValueError("Wrong format for code rate.")

    print(f"PyErasure Simulation\n---------------------------------------")
    print(f"Number of Transmitted Symbols: \t{args.num_symbols}\nSymbol Size (bytes): \t\t{args.symbol_size}\nBlock size: \t\t\t{args.block_size}\nLoss Probability (%): \t\t{args.ploss}\nSeed: \t\t\t\t{args.seed}")

    # Pick the finite field to use for the encoding and decoding.
    field = pyerasure.finite_field.Binary8()
    
    # Allocate some data to encode - fill data_in with random data
    random.seed(seed)
    #data_in = bytearray(os.urandom(encoder.block_bytes))
    data_in = bytearray(random.getrandbits(8) for _ in range(symbols*symbol_bytes))
    #print(data_in)

    elapsed_timeslots = 0 # indicating how many timeslots have elapsed since the beginning of transmission
    transmitted_packets = 0 # counter for the total number of source packets sent from the encoder
    
    offset = 0
    total_coded = 0
    is_seed_set = False # to tune generator's seed

    start = time.time()
    while True: 
        if offset >= len(data_in):
            break
        #maybe use memoryview instead, check if error occurs with indexing
        block_data = data_in[offset:offset + block_size*symbol_bytes] #no error if index exceeds length
        #print(f"{block_data} with length {len(block_data)}")
        offset += block_size*symbol_bytes
        
        current_block_size = symbols % block_size if len(block_data) != block_size*symbol_bytes else block_size
        #print(f"Current block size: {current_block_size}, len of block data: {len(block_data)} bytes")
        # Create encoder and decoder to handle block size data each time (smaller last block size in case of inexact division)
        encoder = pyblock.Encoder(field, current_block_size, symbol_bytes)
        decoder = pyblock.Decoder(field, current_block_size, symbol_bytes)

        # Create generator generator. The generator must similarly be created
        # based on the encoder/decoder.
        generator = pygenerator.RandomUniform(field, encoder.symbols)
        if not is_seed_set:
            generator.set_seed(seed)
            is_seed_set = True

        encoder.set_symbols(block_data)
        
        # Number of coded packets to transmit at the end of the block
        coded_packets_per_block = math.ceil(current_block_size / source_k) * repair_n # will result in more redundancy than SW approach if g is not divided by k
        #print(f"Coded packets: {coded_packets_per_block}")
        total_coded += coded_packets_per_block

        for index in range(encoder.rank):
            symbol = encoder.symbol_data(index)
            transmitted_packets += 1
            elapsed_timeslots += 1
            #print(f"Index {index}: Symbol: {symbol}")
            if random.uniform(0, 100) >= loss_probability:
                decoder.decode_systematic_symbol(symbol, index)
        for r in range(coded_packets_per_block):
            coefficients = generator.generate()
            symbol = encoder.encode_symbol(coefficients)
            #print(f"Coded {symbol} with coeff {coefficients}")
            elapsed_timeslots += 1
            if random.uniform(0, 100) >= loss_probability:
                decoder.decode_symbol(symbol, bytearray(coefficients))
                #print(f"Coded - decoded, rank now {decoder.rank}")
            #else:
            #    print("Coded lost")

    end = time.time()

    print("#####-----Statistics-----#####")
    print(f"Total Transmitted packets: \t{transmitted_packets}")
    print(f"Total coded packets: \t\t{total_coded}")
    print(f"Elapsed timeslots: \t\t{elapsed_timeslots}")
    print(f"Total elapsed time: \t\t{end-start} sec")

    """
    print(f"Total Decoded Packets: \t\t{decoder.delivered_packets}")
    delivery_ratio = decoder.delivered_packets / transmitted_packets
    formatted_delivery_ratio = "%.9f" % delivery_ratio # <class str>!!!
    print(f"Delivery Ratio: \t\t{formatted_delivery_ratio}")
    packet_drop_rate = 1 - (decoder.delivered_packets / transmitted_packets)
    formatted_drop_rate = "%.9f" % packet_drop_rate # <class str>!!!
    print(f"Packet Drop Rate: \t\t{formatted_drop_rate}")
    print(f"Total decoding attempts: \t{decoder.decoding_attempts}")
    if decoder.decoding_attempts != 0:
        avg_dm_size = decoder.dm_size / decoder.decoding_attempts
    else:
        avg_dm_size = 0
    print(f"Average Decoding Matrix Size: \t{avg_dm_size} packets")
    if decoder.delivered_packets != 0:
        avg_inorder_delay = decoder.sum_of_delay / decoder.delivered_packets
    else:
        avg_inorder_delay = 0
    print(f"Average in-order delay: \t{avg_inorder_delay} slots")
    """

if __name__ == "__main__":
    main()
