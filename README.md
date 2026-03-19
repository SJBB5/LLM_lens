Implementation of logit lens and tuned lens as tools to interpret Large Language Models.

Running the run_lens.py file runs the code and produces the visualizations in the outputs folder. The code for how these visualizations are created is in lens/viz.py file.

Viewing the lens_comparison image in the outputs file, we can see the differences in how the normal versus tuned lense interprets the model. The "vanilla" lens is noisy in earlier layers while the tuned lens is much more cleaner and concise in its prediction. 

While the logit and tuned lens give us some insight into what LLMs are thinking, they still have some serious limitations. Both assume the residual stream can be meaningfully projected linearly into vocabulary space at each layer, but mid-network representations may encode abstract intermediate computations that aren't token-like at all, making the "predictions" potentially artifactual.

Claude Code was used in this project. 
