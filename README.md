# Here is E.R.I.S

It's a voice controlled AI made to be able to respond to question, search things on internet and even reading/creating new file (instead of editing them directly for safety reason) fully localy: no information are sent to any services 
It's name stand for "Entité de Raisonnement Intelligent Synthétique" or "Synthetic Intelligent Reasoning Entity" in english.

## Installing 
To use it you need to have [python and pip installed](https://www.python.org/downloads/) (needed python 3.13 and latest version of pip)

Then you need to [download ollama](https://ollama.com/download) (it's the app used to download the ai models)

Then to start it do: ```pip install -r requirements.txt``` to install every needed library (it can take a little while if you don't have any of them).
Afterwards to install the AIs you want either do ```ollama pull [AI MODEL]``` or let the program install it itself

## Customization

You can change quite a few things in the **PARAMS** section in the main.py file (it's still detailed in the file): 

- Enable debug to get more prints with errors messages if needed.
- Change global_prompt.txt or the path to another file with instructions so the ai act different.
- Change the Safe root the get the ai acces to whatever folder you want (*only do it if you are sure of what you are doing*)
- Input device to change which mic is the ai listening to (0 asks at startup).
- command duration is the time in seconds to record after the wake word is detected.
- max context so the ai remember more messages to modify the response according to the need.
- the wake model (it's the name of the .onnx file in *ressources/model*) you can train your own to get a custom wake word [here](https://colab.research.google.com/github/arcosoph/nanowakeword/blob/main/notebooks/Train_Your_First_Wake_Word_Model.ipynb?model_type=dnn)
- The wake sensibility is pretty self-explanatory (the closer to 0, the more sensitive it gets)
- AI agent to change how performant the AI is (made to be used with either gemma4:e2b or more powerful version but you can try SmolLM3-3B if you don't have a powerful enough computer)
- Whisper model to change the performance and size of the speech to text converter (more efficient means more ressources is needed)

Once everything is set-up properly make sure ollama is opened, then you can start it by doing: ```python main.py```

## Performance indication

If you don't have a powerful enough computer to run the main script even after changing params but you still want to use E.R.I.S you can do ```python budget.py```
(you'll need to change the parals for that file too *it's not global*)
this file uses libs that are way more performance friendly **but** it uses a google api for the speech recognition so you need to be connected and it's less private, the voice is also more robotic and less pleasing.