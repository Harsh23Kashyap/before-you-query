# Source boundaries and preflight

The vendored DPQN class and calc_reward bodies exactly match the pinned notebook extraction; only import packaging is added. Preflight source confidence() emits a PyTorch2.2.2 deprecation warning because it uses masked_fill_ on an expanded tensor. This warning is retained; source bodies are not patched. The smoke test produces a normalized finite probability vector and excludes an already known action. It is a compatibility limitation for future PyTorch versions.

The paper Algorithm1 tests budget after paying a query. The notebook instead records full acquisition traces without hard-budget admission. Our postcheck arm implements the pseudocode order; it is not represented as an original notebook hard-budget API. Own masked-minibatch training is a bounded architecture/reward adaptation, not a reproduction of stream training or reported accuracy.

Data: Alpaydin and Kaynak1998, UCI Optical Recognition of Handwritten Digits, DOI10.24432/C50P49, CC BY4.0. This uses the1797-sample sklearn-bundled subset as a new benchmark with a registered random split.16pooled features, acquisition costs and budget scenarios are authored transformations. No clinical interpretation.
