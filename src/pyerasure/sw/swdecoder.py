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

from typing import Tuple, Union
from enum import Enum
import math
import numpy as np

from pyerasure import finite_field


class SWDecoder:
    """
    This is an optimized version of the EEDMDecoder class. It optimizes the memory allocation of the decoder by 
    incorporating circular buffers to store the packets and the corresponding coefficients instead of naively allocating buffers
    of size equal to the total number of transmitted packets. For further information on the applied decoding optimizations, 
    please refer to the EEDMDecoder class, as the decoding functionality remains the same.
    """

    class PacketStatus(Enum):
        MISSING = 0
        PARTIALLY_DECODED = 1
        DECODED = 2

    def __init__(
        self,
        field: Union[finite_field.Binary, finite_field.Binary4, finite_field.Binary8],
        packets: int,
        packet_size_bytes: int,
        coding_depth: int,
        source_per_cycle: int,
        decoding_depth: int,
    ):
        """
        The SWDecoder constructor.
        """
        self._field = field
        self._packets = packets
        self._packet_size_bytes = packet_size_bytes

        self._rank = 0 

        self._min_index = 0 # physical index of the oldest packet currently in the decoding matrix
        self._max_index = -1 # physical index of the newest packet currently in the decoding matrix

        self._coding_window = coding_depth * source_per_cycle 
        if decoding_depth < coding_depth:
            raise ValueError(f"Decoding depth should be at least equal to the coding depth ({decoding_depth}, {coding_depth}).")
        self._decoding_window_size = decoding_depth * source_per_cycle 

        self._packets_data = [None] * self._decoding_window_size 
        self._coefficients = [None] * self._decoding_window_size 
        self._packet_status = [SWDecoder.PacketStatus.MISSING] * self._decoding_window_size

        # Statistics
        self.delivered_packets = 0 # total number of correct packets delivered to the receiver (received and fully decoded) - not measured in-order
        self.complete_decodings = 0 # total number of complete calls of decode_packet() - both DECODED & PARTIALLY_DECODED packets
        self.dm_size = 0 # used to calculate avg decoding matrix size
        self._last_delivered = -1 # index of the latest source packet delivered in-order to the upper layer
        self.packet_delays = {} # dictionary storing packet index and delivery time
        self.current_timeslot = 0 # helper variable for calculating packet delay, avoid changing decode() signature
        self.sum_of_delay = 0 # used to calculate average packet delay
        self.useful_decoded_packets = 0 # counter of packets that were actually decoded and delivered to the application
        self.packet_operations = 0 # counter of packet operations during FS and BS steps
        self.optimal_non_zero_coefficient_operations = 0 # number of non zero coefficients involved in GF operations (optimal case)
        self.actual_coefficient_operations = 0 # number of coefficient GF operations in current implementation  
        self.decodings_counter = 0 # counter of all decoding attempts of possible innovative packets (may not innovative because of linear dependency)  
        # ploss estimation
        self.total_fully_decoded = 0 # total number of fully DECODED packets actually delivered to the receiver
        self.received_coded = 0 # Number of coded packets succesfully received by the decoder - ideally when decode_packet() is called - but we need to exclude swap_decode() cases
        self.delivered_packets_per_estimation_period = 0 # total number of source packets delivered (even out-of-order) to the receiver during a ploss estimation period - public (no getter needed)
        self._first_index_of_estimation_period = 0 # packet index of the first packet of the new ploss estimation period
        self.total_fully_decoded_per_estimation_period = 0 # total number of fully DECODED packets actually delivered to the receiver during an estimation period
        self.received_coded_per_estimation_period = 0 # Number of coded packets succesfully received by the decoder

    def __repr__(self):
        return f"Decoder: Packets:{self.packets}, Packet_size = {self.packet_size_bytes}, DW = {self.decoding_window_size}"

    # Attribute getters & setters
    @property
    def field(
        self,
    ) -> Union[finite_field.Binary, finite_field.Binary4, finite_field.Binary8]:
        """The chosen finite field."""
        return self._field
    
    @property
    def packets(self) -> int:
        """The total number of transmitted source packets."""
        return self._packets

    @property
    def packet_size_bytes(self) -> int:
        """The size of a packet in bytes."""
        return self._packet_size_bytes

    @property
    def rank(self) -> int:
        """The rank of the decoding matrix."""
        return self._rank
    
    @property
    def coding_window(self) -> int:
        """The coding window size."""
        return self._coding_window
    
    @coding_window.setter
    def coding_window(self, value: int):
        """A setter for the coding window size."""
        self._coding_window = value

    # Pointers for handling the decoding matrix size
    
    @property
    def min_index(self) -> int:
        """The index of the oldest packet in the decoding matrix."""
        return self._min_index
    
    @min_index.setter
    def min_index(self, value: int):
        """Setter function to update the value of the pointer min_index."""
        self._min_index = value

    @property
    def max_index(self) -> int:
        """The index of the most recent index seen/received by the decoder."""
        return self._max_index
    
    @max_index.setter
    def max_index(self, value: int):
        """Setter function to update the value of the pointer max_index."""
        self._max_index = value
    
    @property
    def decoding_window_size(self) -> int:
        """The decoding window size."""
        return self._decoding_window_size

    @decoding_window_size.setter
    def decoding_window_size(self, value: int):
        """A setter for the decoding window size."""
        self._decoding_window_size = value
    
    @property
    def last_delivered(self) -> int:
        """A pointer of the last packet delivered in order to the receiver."""
        return self._last_delivered

    @last_delivered.setter
    def last_delivered(self, value: int):
        """A setter for the last_delivered pointer."""
        self._last_delivered = value

    # ploss estimation helper functions
    def reset_estimation_counters(self):
        self.delivered_packets_per_estimation_period = 0
        self.total_fully_decoded_per_estimation_period = 0
        self.received_coded_per_estimation_period = 0

    @property
    def first_index_of_estimation_period(self) -> int:
        return self._first_index_of_estimation_period
    
    @first_index_of_estimation_period.setter
    def first_index_of_estimation_period(self, value: int):
        self._first_index_of_estimation_period = value

    # Calculate channel loss rate over the entire simulation - For compatibility reasons with older db files
    def estimate_channel_loss_rate(self, code_rate: tuple[int,int]) -> float:
        if code_rate is None:
            raise ValueError("Code Rate should be known at the receiver side.")
        sent_source_packets = self.max_index + 1
        total_sent_packets = math.ceil(sent_source_packets/(code_rate[0]/code_rate[1]))
        total_coded_packets = total_sent_packets - sent_source_packets
        lost_source_packets = sent_source_packets - self.delivered_packets 
        lost_coded_packets = total_coded_packets - self.received_coded
        ploss = (lost_source_packets + lost_coded_packets + self.total_fully_decoded)/total_sent_packets
        return ploss

    # Calculate channel loss rate over a fixed estimation period
    def calculate_channel_loss_rate(self, code_rate: tuple[int,int]) -> float:
        if code_rate is None:
            raise ValueError("Code Rate should be known at the receiver side.")
        sent_source_packets = self.max_index - self.first_index_of_estimation_period + 1
        total_sent_packets = math.ceil(sent_source_packets/(code_rate[0]/code_rate[1]))
        total_coded_packets = total_sent_packets - sent_source_packets
        lost_source_packets = sent_source_packets - self.delivered_packets_per_estimation_period 
        lost_coded_packets = total_coded_packets - self.received_coded_per_estimation_period
        ploss = (lost_source_packets + lost_coded_packets + self.total_fully_decoded_per_estimation_period)/total_sent_packets
        return ploss

    def update_window(self, k: int, coding_depth: int):
        """We need to change the knowledge of the coding window size 
        when CW gets updated. However, we also need to modify the 
        DW since its size depends somehow on CW. This implementation
        assumes CW=DW in the optimization model.
        """
        new_window = coding_depth*k
        count = self.max_index - self.min_index + 1

        if self.coding_window == new_window:
            # print(f"##### Decoder: Configuration remains the same: (CW={self.coding_window}, DW={self.decoding_window_size}, Min index: {self.min_index} , Max index={self.max_index})")
            return
        
        # print(f"##### ----- DECODER'S OLD CONTENTS ----- #####")
        # print(f"1. CW={self.coding_window}, DW={self.decoding_window_size}, Min index: {self.min_index} , Max index={self.max_index}, Len: {self.max_index - self.min_index + 1}")

        new_packets_buffer = [None] * new_window
        new_coefficients_buffer = [None] * new_window
        new_status_buffer = [SWDecoder.PacketStatus.MISSING] * new_window

        if count > new_window:
            count = new_window
            self.min_index = self.max_index - count + 1
        self.update_min_index()

        self._coefficients = self.__resize_coefficient_vectors(new_window)

        for index in range(count):
            current_index = self.min_index + index
            new_packets_buffer[current_index % new_window] = self._packets_data[current_index % self.decoding_window_size]
            new_coefficients_buffer[current_index % new_window] = self._coefficients[current_index % self.decoding_window_size]
            new_status_buffer[current_index % new_window] = self._packet_status[current_index % self.decoding_window_size]

        # assume CW = DW
        self.coding_window = new_window
        self.decoding_window_size = new_window    
        self._packets_data = new_packets_buffer
        self._coefficients = new_coefficients_buffer
        self._packet_status = new_status_buffer

        # print(f"3. After update: New DW={self.decoding_window_size}, Min index: {self.min_index} , Max index={self.max_index}, Len: {self.max_index - self.min_index + 1}")

    def __resize_coefficient_vectors(self, new_size: int):
        matrix_range = self.max_index - self.min_index + 1
        rows = len(self._coefficients)
        new_matrix = [None] * rows
        valid_range = min(matrix_range, new_size)
        offsets = np.arange(valid_range)
        seq_nums = self.min_index + offsets
        new_indices = seq_nums % new_size

        for i, old_row in enumerate(self._coefficients):
            if old_row is None:
                continue

            np_old_row = np.frombuffer(old_row, dtype=np.uint8)
            np_new_row = np.zeros(new_size, dtype=np.uint8)
            
            old_indices = seq_nums % len(old_row)
            np_new_row[new_indices] = np_old_row[old_indices]
            
            # Store result as bytearray
            new_matrix[i] = bytearray(np_new_row.tobytes())

        return new_matrix


    def is_packet_missing(self, index: int) -> bool:
        """
        Check if a packet is missing.

        :param index: The index of the packet.
        :return: True if the packet is missing.
        """
        return self._packet_status[index % self.decoding_window_size] == SWDecoder.PacketStatus.MISSING

    def is_packet_pivot(self, index: int) -> bool:
        """
        Check if a packet is a pivot packet.

        :param index: The index of the packet.
        :return: True if the packet is a pivot packet.
        """
        return self._packet_status[index % self.decoding_window_size] != SWDecoder.PacketStatus.MISSING

    def is_packet_decoded(self, index: int) -> bool:
        """
        Check if a packet is decoded.

        :param index: The index of the packet.
        :return: True if the packet is decoded.
        """
        if self._packet_status[index % self.decoding_window_size] != SWDecoder.PacketStatus.DECODED:
            # if decoding has occurred but the status of the packets is not updated yet
            if self.__is_coefficients_decoded(index):
                self._packet_status[index % self.decoding_window_size] = SWDecoder.PacketStatus.DECODED
                self.total_fully_decoded += 1
                self.total_fully_decoded_per_estimation_period += 1
                return True
            return False
        else:
            return True
        
    def __is_coefficients_decoded(self, index: int):
        """
        Check if the coefficients at the given index are decoded.

        :param index: The index of the coefficients.
        :return: True if the coefficients are decoded, False otherwise.
        """
        coefficients = self.coefficients(index)
        if coefficients is None:
            return False

        # Iterate through the active decoding window
        for i in range(self.min_index, self.max_index + 1):
            if i == index:
                continue
            # Warning: coefficients is a circular buffer of size DW.
            val = self.field.get_value(coefficients, i % self.decoding_window_size)
            if val != 0:
                return False

        return True

    def packet_data(self, index: int) -> bytearray:
        """
        Get the data of a packet.

        :param index: The index of the packet.
        """
        if index >= self.packets:
            raise ValueError(f"Invalid packet index {index}.")
        return self._packets_data[index % self.decoding_window_size]

    def coefficients(self, index: int) -> bytearray:
        """
        Get the coefficients of a packet.

        :param index: The index of the packet.
        """
        if index >= self.packets:
            raise ValueError(f"Invalid packet index {index}")
        return self._coefficients[index % self.decoding_window_size]

    def update_min_index(self):
        count = 0
        while count <= self.max_index:
            if self.is_packet_missing(self.min_index) or self.is_packet_decoded(self.min_index):
                if self.max_index - self.min_index < self.coding_window:
                    # missing packets without any related information cannot be decoded if their index exceeds the current coding window
                    # decoded packets shall be removed if their index is not in the range of the active coding window
                    return
            else:
                # partially decoded packet
                if self.max_index - self.min_index < self.decoding_window_size:
                    assert self._packet_status[self.min_index % self.decoding_window_size] == SWDecoder.PacketStatus.PARTIALLY_DECODED
                    # Partially decoded packets that are in the range of the decoding window should be checked for dependencies 
                    # with missing packets. If they rely on missing packets that are outside CW, then they can be removed.
                    current_oldest_coefficients = self.coefficients(self.min_index)
                    
                    # We need to find non-zero indices within the active window range
                    nonzero_indices = []
                    for i in range(self.min_index, self.max_index + 1):
                        val = self.field.get_value(current_oldest_coefficients, i % self.decoding_window_size)
                        if val != 0:
                            nonzero_indices.append(i)
                    
                    if not nonzero_indices:
                        # Should not happen if it's partially decoded
                        pass
                    else:
                        # if second non zero index outside current coding window, remove partially decoded packet
                        if len(nonzero_indices) > 1:
                            if self.max_index - nonzero_indices[1] < self.coding_window:
                                return

            self.__clear_delivered_packet_contents(self.min_index)
            self.min_index += 1
            count += 1

            if self.last_delivered + 1 < self.min_index:
                self.packet_delays[self.last_delivered + 1] = -1
                self.last_delivered += 1
                self.__compute_inorder_delay()


    def __update_packet_status(self):
        """
        Helper function to update packet status of previous partially decoded packets that became decoded
        """
        for index in range(self.min_index, self.max_index + 1):
            if self._packet_status[index % self.decoding_window_size] != SWDecoder.PacketStatus.DECODED and self.__is_coefficients_decoded(index):
                self._packet_status[index % self.decoding_window_size] = SWDecoder.PacketStatus.DECODED
                self.total_fully_decoded += 1
                self.delivered_packets += 1
                if index >= self.first_index_of_estimation_period:
                    self.delivered_packets_per_estimation_period += 1
                    self.total_fully_decoded_per_estimation_period += 1
                self.useful_decoded_packets += 1
    
    def __clear_delivered_packet_contents(self, index: int):
        # Helper function to reset status, contents and coefficients for a packet with id = index that moves outside the active decoding window
        self._packet_status[index % self.decoding_window_size] = SWDecoder.PacketStatus.MISSING
        self._packets_data[index % self.decoding_window_size] = None
        self._coefficients[index % self.decoding_window_size] = None

    # function to calculate in-order packet delay
    def __compute_inorder_delay(self):
        count = 0
        while count <= self.max_index:
            if self.last_delivered + 1 >= self.packets:
                return
            if self.packet_delays.get(self.last_delivered + 1) == None:
                return
            if self._packet_status[(self.last_delivered + 1) % self.decoding_window_size] != SWDecoder.PacketStatus.DECODED:
                return
            if self._packet_status[(self.last_delivered + 1) % self.decoding_window_size] == SWDecoder.PacketStatus.DECODED:
                if self.packet_delays.get(self.last_delivered + 1) is None:
                    print(f"Packet_delay of LD+1={self.last_delivered+1} is NONE. Abort.")
                packet_delay = self.current_timeslot - self.packet_delays.get(self.last_delivered + 1)
                self.sum_of_delay += packet_delay
                self.packet_delays[self.last_delivered + 1] = packet_delay
                self.last_delivered += 1
                count += 1
    
    # helper function - for average delay of packets remaining in the buffer at the end of transmission
    def sum_delay_of_last(self):
        for index in range(self.last_delivered + 1, self.packets):
            if self._packet_status[index % self.decoding_window_size] != SWDecoder.PacketStatus.DECODED:
                self.packet_delays[index] = -1
            else:
                packet_delay = self.current_timeslot - self.packet_delays.get(index)
                self.sum_of_delay += packet_delay
                self.packet_delays[index] = packet_delay

    # helper function to store the start time of source packets
    def update_timestamps(self, index: int, timeslot: int):
        if index not in self.packet_delays.keys():
            self.packet_delays[index] = timeslot

    def __map_linear_coefficients_to_circular(self, linear_coeffs: bytearray, start_index: int, end_index: int) -> bytearray:
        """
        Maps a linear buffer of coefficients, whose bounds are given by the pointers
        start_index and end_index, into a circular buffer of size self.decoding_window_size.
        """
        circ_coeffs = bytearray(self.field.elements_to_bytes(self.decoding_window_size))
        
        current_idx = start_index
        input_len = end_index - start_index + 1
        
        for i in range(input_len):
            val = self.field.get_value(linear_coeffs, i)
            if val != 0:
                self.field.set_value(circ_coeffs, (current_idx + i) % self.decoding_window_size, val)
                
        return circ_coeffs

    def decode_packet(self, packet_data: bytearray, coefficients_linear: bytearray, window_bounds: Tuple[int,int]):
        """
        Feed a coded packet to the EEDMDecoder.

        :param packet_data: The data of the packet assumed to be packet_size_bytes
                            bytes in size.
        :param coefficients: The coding coefficients that describe the
                            encoding performed on the packet.
        :param window_bounds: Start and end index of the coding window. 
                            Used to update max_index in EEDMDecoder.
        """

        assert window_bounds[1] - window_bounds[0] + 1 <= self._coding_window
        # if coded packet's upper bound is larger than max_index, there is high probability that the packet is innovative
        # But if the corresponding coefficients equal 0, it is not (at least for indexes after max_index). 
        # If we update max_index, we need to update min_index as well
        # otherwise, the decoder's decoding window will be even larger and there is some probability that the pivot index 
        # is detected in that temporary (but wrong) "extension" of the decoding window.
        # Implemented approach: Check corresponding coefficients value. If not zero, the packet is innovative and indexes should be updated.

        # We must check if we should really extend the window before mapping coefficients
        if self.max_index < window_bounds[1]:
            # We want to check coefficients in the range [max_index + 1, window_bounds[1]]
            start_index = max(self.max_index + 1, window_bounds[0])
            # Map sequence number to buffer index (0 = window_bounds[0])
            buffer_idx_start = start_index - window_bounds[0]
            # Check if the relevant tail of the buffer has any non-zeros
            tail_coefficients = coefficients_linear[buffer_idx_start:]
            if any(c != 0 for c in tail_coefficients):
                self.max_index = window_bounds[1]
                self.update_min_index()


        # Convert linear coefficients to a circular layout
        coefficients = self.__map_linear_coefficients_to_circular(
            coefficients_linear, window_bounds[0], window_bounds[1]
        )
        
        # decide if the received packet is linearly dependent - if so discard it without processing to avoid computational overhead
        # check if there is any missing packet in the DW (for which the coded packet can compensate)
        # if the max missing index is not covered by the coded packet, then coded packet is discarded (not useful) and the window is advanced
        losses = []
        [losses.append(index) for index in range(self.min_index, self.max_index + 1) if self._packet_status[index % self.decoding_window_size] == SWDecoder.PacketStatus.MISSING]
        maxloss = max(losses) if len(losses) > 0 else -1
        if (len(losses) == 0 or (len(losses) > 0 and maxloss < window_bounds[0])):
            return
        # A coded packet is also not useful when the maxloss > window_bounds[1]. However, this can happen only if the order of packet arrival is different. 
        # Here, this is not possible as packets are received in the order they were sent (point to point channel).
        self.decodings_counter += 1
        
        pivot_index = self.__forward_substitute_to_pivot(packet_data, coefficients)   
        if pivot_index is None:
            return
        if not self.field.is_binary():
            self.__normalize(packet_data, coefficients, pivot_index)
        self.__forward_substitute_from_pivot(packet_data, coefficients, pivot_index)
        self.__backward_substitute(packet_data, coefficients, pivot_index)

        # Store coded packet
        self._packets_data[pivot_index % self.decoding_window_size] = packet_data
        self._coefficients[pivot_index % self.decoding_window_size] = coefficients
        
        if self.__is_coefficients_decoded(pivot_index):
            self._packet_status[pivot_index % self.decoding_window_size] = SWDecoder.PacketStatus.DECODED
            self.total_fully_decoded += 1
            self.delivered_packets += 1
            if pivot_index >= self.first_index_of_estimation_period:
                self.delivered_packets_per_estimation_period += 1
                self.total_fully_decoded_per_estimation_period += 1
            self.useful_decoded_packets += 1
        else:
            self._packet_status[pivot_index % self.decoding_window_size] = SWDecoder.PacketStatus.PARTIALLY_DECODED
        
        self._rank += 1
        self.complete_decodings += 1
        self.dm_size += (self.max_index - self.min_index + 1)

        self.__update_packet_status()

        # calculate in order delay
        if self.is_packet_decoded(pivot_index) and pivot_index == self.last_delivered + 1:
            self.last_delivered += 1
            packet_delay = self.current_timeslot - self.packet_delays.get(pivot_index)
            self.sum_of_delay += packet_delay
            self.packet_delays[pivot_index] = packet_delay
        self.__compute_inorder_delay()
        
        if pivot_index > self.max_index:
            self.max_index = pivot_index
        self.update_min_index()
        
        # print("\n#####-----decode_packet() - status AFTER BS & STORING-----#####")
        # for i in range(self.min_index, self.max_index + 1):
        #     print(i, ":", " packet Status ", self._packet_status[i % self.decoding_window_size])
        # print(f"decode_packet(): AFTER Min Index={self.min_index}, Max Index={self.max_index}")
        

    def decode_systematic_packet(self, packet_data: bytearray, index: int):
        """
        Feed a systematic, i.e, un-coded packet to the decoder.

        :param packet_data: The data of the packet assumed to be packet_size_bytes
        bytes in size.
        :param index: The index of the given packet.
        """

        assert self.max_index <= index
        if self.max_index < index:
            self.max_index = index
            self.update_min_index()

        if index >= self.packets:
            raise ValueError(f"Invalid packet index {index}")
        
        if self.is_packet_decoded(index):
            return

        if self.is_packet_pivot(index):
            self.__swap_decode(packet_data, index)

        # Store the packet
        self._packets_data[index % self.decoding_window_size] = packet_data
        temp_coeffs = bytearray(self.field.elements_to_bytes(self.decoding_window_size))
        self.field.set_value(temp_coeffs, index % self.decoding_window_size, 1)
        
        self._coefficients[index % self.decoding_window_size] = temp_coeffs
        self._packet_status[index % self.decoding_window_size] = SWDecoder.PacketStatus.DECODED

        self._rank += 1
        self.delivered_packets += 1
        if index >= self.first_index_of_estimation_period:
            self.delivered_packets_per_estimation_period += 1

        # calculate in order delay
        if index == self.last_delivered + 1:
            self.last_delivered += 1
            packet_delay = self.current_timeslot - self.packet_delays.get(index)
            self.sum_of_delay += packet_delay
            self.packet_delays[index] = packet_delay
        self.__compute_inorder_delay()

        if index > self.max_index:
            self.max_index = index

        self.update_min_index()


    def __operate_on_circular_vector(self, target_vector: bytearray, source_vector: bytearray, coefficient, packet_data_target=None, packet_data_source=None, start_logical_index=None):
        """
        Helper function to perform a vector operation on circular buffers.
        It operates ONLY on the current active decoding window (min_index to max_index).
        """

        # Default is min_index if not provided
        if start_logical_index is None:
            start_logical_index = self.min_index

        start_index = start_logical_index % self.decoding_window_size
        length = self.max_index - start_logical_index + 1

        full_target = memoryview(target_vector)
        full_source = memoryview(source_vector)
        
        end_index = start_index + length
        
        if end_index <= self.decoding_window_size:
            # Contiguous block: [ ... start ... end ... ]
            sl_target = full_target[start_index : end_index]
            sl_source = full_source[start_index : end_index]
            
            self.actual_coefficient_operations += len(sl_source)
            self.optimal_non_zero_coefficient_operations += sum(x > 0 for x in list(sl_source))
            
            self.field.vector_multiply_subtract_into(sl_target, sl_source, coefficient)
            
        else:
            # Wrapped block: [ ... end ... start ... ]
            # Part A: start_index to End of Buffer
            len_a = self.decoding_window_size - start_index
            sl_target_a = full_target[start_index:]
            sl_source_a = full_source[start_index:]
            
            # Part B: 0 to remaining length
            len_b = length - len_a
            sl_target_b = full_target[:len_b]
            sl_source_b = full_source[:len_b]
            
            total_len = len(sl_source_a) + len(sl_source_b)
            self.actual_coefficient_operations += total_len
            non_zero_coeffs = sum(x > 0 for x in list(sl_source_a)) + sum(x > 0 for x in list(sl_source_b))
            self.optimal_non_zero_coefficient_operations += non_zero_coeffs
            
            self.field.vector_multiply_subtract_into(sl_target_a, sl_source_a, coefficient)
            
            self.field.vector_multiply_subtract_into(sl_target_b, sl_source_b, coefficient)

        assert packet_data_target is not None
        assert packet_data_source is not None
        self.field.vector_multiply_subtract_into(packet_data_target, packet_data_source, coefficient)


    def __forward_substitute_to_pivot(
        self, packet_data: bytearray, coefficients: bytearray
    ) -> int:
        """
        Forward substitute the given packet to the pivot packet.

        :param packet_data: The data of the packet.
        :param coefficients: The coefficients of the packet.
        :return: The index of the pivot packet, or none if no pivot packet
        """

        for index in range(self.min_index, self.max_index + 1):
            coefficient = self.field.get_value(coefficients, index % self.decoding_window_size)
            
            if coefficient == 0:
                continue

            if not self.is_packet_pivot(index):
                return index
            
            self.packet_operations += 1
            
            self.__operate_on_circular_vector(
                target_vector=coefficients, 
                source_vector=self.coefficients(index), 
                coefficient=coefficient,
                packet_data_target=packet_data,
                packet_data_source=self.packet_data(index)
            )

        return None

    def __forward_substitute_from_pivot(
        self, packet_data: bytearray, coefficients: bytearray, pivot: int
    ):
        """
        Forward substitute the given packet from the pivot packet.

        :param packet_data: The data of the packet.
        :param coefficients: The coefficients of the packet.
        :param pivot: The index of the pivot packet.
        """
       
        for index in range(pivot + 1, self.max_index + 1):
            coefficient = self.field.get_value(coefficients, index % self.decoding_window_size)

            if coefficient == 0:
                continue

            if not self.is_packet_pivot(index):
                continue
            
            self.packet_operations += 1
            
            self.__operate_on_circular_vector(
                target_vector=coefficients, 
                source_vector=self.coefficients(index), 
                coefficient=coefficient,
                packet_data_target=packet_data,
                packet_data_source=self.packet_data(index),
                start_logical_index=pivot + 1
            )

    def __backward_substitute(
        self, packet_data: bytearray, coefficients: bytearray, pivot_index: int
    ):
        """
        Backward substitute the given packet.

        :param packet_data: The data of the packet.
        :param coefficients: The coefficients of the packet.
        :param pivot_index: The index of the pivot packet.
        """
        # We found a "1" that nobody else had as pivot, we now
        # subtract this packet from other coded packets
        # - if they have a "1" at our pivot position
        for index in range(self.min_index, self.max_index + 1):

            if index == pivot_index:
                # We cannot backward substitute into our self
                continue
            if self.is_packet_decoded(index):
                # We know that we have no non-zero elements
                # besides the pivot position.
                continue
            if self.is_packet_missing(index):
                # We do not have a packet here yet
                continue

            coefficient = self.field.get_value(self.coefficients(index), pivot_index % self.decoding_window_size)

            if coefficient == 0: 
                continue
            
            self.packet_operations += 1

            self.__operate_on_circular_vector(
                target_vector=self.coefficients(index),
                source_vector=coefficients,
                coefficient=coefficient,
                packet_data_target=self.packet_data(index),
                packet_data_source=packet_data
            )

    def __normalize(self, packet_data: bytearray, coefficients: bytearray, index: int):
        """
        Normalize the given packet.

        :param packet_data: The data of the packet.
        :param coefficients: The coefficients of the packet.
        :param index: The index of the packet.
        """
        coefficient = self.field.get_value(coefficients, index % self.decoding_window_size)

        inverted_coefficient = self.field.invert(coefficient)
        
        self.field.vector_multiply_into(
            coefficients,
            inverted_coefficient,
        )

        self.field.vector_multiply_into(packet_data, inverted_coefficient)

    def __swap_decode(self, packet_data: bytearray, index: int):
        """
        Swap the given packet with an existing coded packet.

        :param packet_data: The data of the packet.
        :param index: The index of the packet.
        """
        packet_i = self.packet_data(index)
        coefficients_i = self.coefficients(index)
        self._packet_status[index % self.decoding_window_size] = SWDecoder.PacketStatus.MISSING
        self._rank -= 1

        # Subtract the new pivot packet
        self.field.set_value(coefficients_i, index % self.decoding_window_size, 0)
        self.field.vector_add_into(packet_i, packet_data)
        # Process the new coded packet: we know that it must
        # contain a larger pivot id than the current (unless it is reduced
        # to all zeroes).
        self.decode_packet(packet_i, coefficients_i, (self.min_index, self.max_index))