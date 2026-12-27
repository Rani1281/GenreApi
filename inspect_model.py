import torch

PATH = "models/exported_gtzan_cnn.pt2"

try:
    m = torch.export.load(PATH)
    print('CASE A: ExportedProgram')
    print(m)
except Exception as e:
    print('Not TorchScript (' + type(e).__name__ + '). Trying regular torch.load...')
    obj = torch.load(PATH, map_location='cpu', weights_only=False)
    if isinstance(obj, dict):
        print('CASE B: a dict (state_dict or checkpoint). Keys:')
        print(list(obj.keys())[:15])
    else:
        print('CASE C: a whole pickled model of type', type(obj))


# current results: A ExportedProgram