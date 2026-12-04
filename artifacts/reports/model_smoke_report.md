# Model smoke test

- Generated (UTC): 2026-12-04T10:58:58+00:00
- Code commit: `b340863b5e74c414fb4b1cf9fe11742075dbfc6a` (code changed since commit: True)
- Settings: {'what': 'all', 'epochs': 6, 'fraction': 0.03, 'imgsz': 320, 'classifier_pretrained': True}
- **Verdict: PASS**

These checks show that the data, the labels and both architectures fit together. They say nothing about accuracy: a few epochs on a few images prove nothing about quality.

| check | result | detail |
|---|---|---|
| arch1_detector_2class: data.yaml classes | ok | {0: 'Reflective', 1: 'Non-Reflective'} |
| arch1_detector_2class: pretrained model loads | ok | yolo26s.pt: task detect, 10.0M parameters |
| arch1_detector_2class: head rebuilt for our classes | ok | nc=2 |
| arch1_detector_2class: training loss goes down | ok | 8.785 -> 8.738 over 6 epochs (192s on this CPU) |
| arch1_detector_2class: trained model gives boxes | ok | 300 boxes on 0erhgHdlRTHkaLoU0WbI.jpg (accuracy is not judged here) |
| arch2_detector_1class: data.yaml classes | ok | {0: 'sign'} |
| arch2_detector_1class: pretrained model loads | ok | yolo26s.pt: task detect, 10.0M parameters |
| arch2_detector_1class: head rebuilt for our classes | ok | nc=1 |
| arch2_detector_1class: training loss goes down | ok | 6.983 -> 6.836 over 6 epochs (140s on this CPU) |
| arch2_detector_1class: trained model gives boxes | ok | 300 boxes on 0erhgHdlRTHkaLoU0WbI.jpg (accuracy is not judged here) |
| classifier: crops found | ok | 898 train crops, class weights [0.7533556818962097, 1.4867550134658813] |
| classifier: training transform | ok | tensor (3, 224, 224) |
| classifier: model output | ok | logits (2, 2), 27.8M parameters, pretrained=True |
| classifier: loss goes down on a small balanced sample | ok | 0.515 -> 0.014 over 12 steps (52s) |
| classifier: probabilities | ok | each row sums to 1 |
| pipeline: crop windows equal the training crops (within 1 px) | ok | 16 of 16 windows on 12 validation images |
| pipeline: crops are classified | ok | 16 crops classified |
