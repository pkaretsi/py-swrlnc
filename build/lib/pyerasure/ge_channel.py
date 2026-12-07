import random
import argparse
from enum import Enum

# This is an enhanced implementation of a Gilbert Elliott channel which receives as input ploss and burst duration and generates
# the Markovian process. It also contains methods to update channel characteristics for scenarios incorporating dynamic channels.
# We assume that only the transition probabilities change when the channel conditions evolve and not the probability of losses in
# each state.

class GEChannel: 

    class ChannelState(Enum):
        GOOD = 1
        BAD = 0

    def __init__(self, ploss, burst_duration, pe_g, pe_b):
        self.prob_b2g = 1 / burst_duration
        self.prob_g2b = (self.prob_b2g*abs(pe_g - ploss)) / abs(ploss - pe_b)   
        self.pe_g = pe_g
        self.pe_b = pe_b
        self.current_state = GEChannel.ChannelState.GOOD  # Assume starting in good state
        self.rng_loss = random.Random()  

    def set_seed(self, seed: int):
        """
        Set the state of the channel's loss generator. The coefficient generator
        will always produce the same set of coefficients for a given seed.

        :param seed: The seed that will set the state of the generator.
        """
        self.rng_loss.seed(seed)

    def occurred_GE_erasure(self) -> bool:
        """
        Function updating the state of the channel and deciding if the transmitted packet is lost.

        :return True if the packet was erased.
        """
        # Determine channel state
        if self.current_state == GEChannel.ChannelState.GOOD:
            if self.rng_loss.uniform(0, 1) < self.prob_g2b:
                self.current_state = GEChannel.ChannelState.BAD
        else:
            if self.rng_loss.uniform(0, 1) < self.prob_b2g:
                self.current_state = GEChannel.ChannelState.GOOD

        # Check if erasure occurs
        if self.current_state == GEChannel.ChannelState.GOOD:
            return self.rng_loss.uniform(0, 1) < self.pe_g
        else:
            return self.rng_loss.uniform(0, 1) < self.pe_b


    def update_channel(self, avg_ploss: float, burst_duration: int):
        """
        Function updating the transition probabilities after changing the expected channel loss rate and the burst duration.
        """
        self.prob_b2g = 1 / burst_duration
        self.prob_g2b = (self.prob_b2g*abs(self.pe_g - avg_ploss)) / abs(avg_ploss - self.pe_b)  

    def calculate_average_ploss(self) -> float:
        return (self.pe_g*(self.prob_b2g/(self.prob_g2b + self.prob_b2g))) + self.pe_b*(self.prob_g2b/(self.prob_g2b + self.prob_b2g))

    def __repr__(self):
        return f"GE channel: Ploss:{self.calculate_average_ploss()}, Burst Duration: {1 / self.prob_b2g} packets"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ploss", default = 0.1, required = False, help = "Channel's average packet loss probability (in range [0,1])")
    parser.add_argument("--burst_duration", default = 4, required = False, help = "Average burst duration during the Bad state (in packets)")
    parser.add_argument("--pe_g", default = 0, required = False, help = "Packet erasure probability in Good state")
    parser.add_argument("--pe_b", default = 1, required = False, help = "Packet erasure probability in Bad state")
    parser.add_argument("--seed", default = 5, required = False, help = "Seed to control randomness")

    args = parser.parse_args()

    ploss = float(args.ploss)
    burst_duration = int(args.burst_duration)
    pe_g = float(args.pe_g)
    pe_b = float(args.pe_b)
    seed = int(args.seed)

    channel = GEChannel(ploss, burst_duration, pe_g, pe_b)
    channel.set_seed(seed)
    print(f"Transition probability GOOD to BAD: {channel.prob_g2b}\n"
          f"Transition probability BAD to GOOD: {channel.prob_b2g}\n")

    # Simulate transmission of 100 packets
    # for i in range(100):
    #     if channel.occurred_GE_erasure():
    #         print(f"Packet {i+1} lost")
    #     else:
    #         print(f"Packet {i+1} received")
        
    channel.update_channel(0.2, burst_duration)
    print(f"Transition probability GOOD to BAD: {channel.prob_g2b}\n"
          f"Transition probability BAD to GOOD: {channel.prob_b2g}\n")
    
if __name__ == "__main__":
    main()
