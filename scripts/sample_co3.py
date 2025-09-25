import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from PIL import Image
import numpy as np
from composers.Co3 import Co3
from composers.utils_custom import seed_everything
import json
# import spacy
import stanza
import pyrallis
from composers.config import Co3Config

from composers.utils.ptp_utils import get_prompts_and_concepts_coarse

def get_result_path(opt, prefix=None)-> str:
    if prefix is None:
        prefix = f"./output/test/{opt.prompt}_{opt.seed}"
    if not prefix.endswith('/'):
        prefix = prefix + '/'
    if opt.use_cfgpp:
        prefix += f"cfgpp{opt.guidance_scale}_"
    else:
        prefix += f"cfg{opt.guidance_scale}_"
    return prefix

def get_prompts_and_concepts_string(config, nlp):
    '''
    config.prompt_orig: full prompt
    config.prompt: NOUN chunks w/o adjectives + full_prompt
    config.concepts: NOUN chunks w/ adjectives + full prompt
    returns
    ------
    prompts = [full_prompt] + <NOUN chunks w/o adjectives>
    concepts =  <NOUN chunks w/ adjectives> + background (which is currently set to full prompt)
    prompts_single: should be used in the MoLE stage later. 
    '''
    prompt_orig = config.prompt_orig 

    prompts, concepts = get_prompts_and_concepts_coarse(prompt_orig, nlp,
                                                 remove_adj_from_contrastive_prompts=True,
                                                 remove_art_from_contrastive_prompts=True) #! hardcoded
    concept_bg = prompt_orig
    prompt = "+".join(prompts) + f"+{prompt_orig}"
    concepts = concepts + [concept_bg]
    concept = "+".join(concepts)
    prompt_single = concept
    # assert len(self.prompt_sep) == self.concept_num, "prompt and concepts both should include background concept" #! Todo: Removed temporarily. Uncomment if needed.

    # prompts = prompts + prompt_sep
    return prompt, concept, prompt_single 

def prepare_prompts(config):
    prompt_sep = config.prompt.split('+')
    concepts = config.concepts.split('+')
    prompts = []
    prompts.append(config.prompt_orig)
    concept_num = len(concepts)
    config.concept_num = concept_num
    # prompts_single = prompt_sep[:concept_num-1] #Todo: need to handle when number of concepts is 2
    # self.prompts_single = self.prompt_sep[:len(self.prompt_sep)-1]  # This should include ["a cat", "a dog"], ["photo of a cat running", "photo of a dog running"]
    config.prompts_single = concepts
    config.prompt = prompts + prompt_sep
    return config



@pyrallis.wrap()
def main(opt: Co3Config):

    root_output_path = get_result_path(opt, prefix=opt.output_path)
    root_output_path_all = get_result_path(opt, prefix=opt.output_path)
    sdcorr = Co3(opt)
    print(f"opt:{opt}")

    for seed in opt.seeds:
        opt.seed = seed
        opt.output_path = root_output_path+f"/seed-{seed}"
        opt.output_path_all = root_output_path_all+f"/seed-{seed}"
        
        seed_everything(opt.seed)
        sdcorr.config = opt
        sdcorr.prepare_prompts(opt)
        sdcorr.prepare_embeds()
        img = sdcorr.run_sampling()
        img[0].save(os.path.join(opt.output_path, f"{opt.prompt_orig}.png"))

    

if __name__ == "__main__":
    main()