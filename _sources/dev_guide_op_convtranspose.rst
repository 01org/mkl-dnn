:orphan:

.. index:: pair: page; ConvTranspose
.. _doxid-dev_guide_op_convtranspose:

ConvTranspose
=============

General
~~~~~~~

ConvTranspose operation performs the same computation as calculating the gradient with regard to :math:`\src` of Convolution operation. To see the difference visually, you can go to `visualization page <https://github.com/vdumoulin/conv_arithmetic/blob/master/README.md#transposed-convolution-animations>`__.

Operation attributes
~~~~~~~~~~~~~~~~~~~~

===========================================================================================================================  ==================================================================================  ===========  =====================================================================  =====================  
Attribute Name                                                                                                               Description                                                                         Value Type   Supported Values                                                       Required or Optional   
===========================================================================================================================  ==================================================================================  ===========  =====================================================================  =====================  
:ref:`strides <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a3372f3d8ac7d6db0997a8fe6b38d549a>`          Controls the strides the weights tensor is moved when computing convolution         s64          A s64 list containing positive values                                  Required               
:ref:`pads_begin <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684ad9563b69290681059378cb6b98127310>`       Controls number of zeros to be add to the front/top/left of spatial dimensions      s64          A s64 list containing non-negative values                              Required               
:ref:`pads_end <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684ae9dcd3256fd8b6e2b6385091cffe2cd6>`         Controls number of zeros to be add to the back/bottom/right of spatial dimensions   s64          A s64 list containing non-negative values                              Required               
:ref:`dilations <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684acbcf9c952f6e423b94fe04593665b49e>`        Controls the amount of stretching the kernel before convolution                     s64          A s64 list containing positive values (>1 means dilated convolution)   Required               
:ref:`auto_pad <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a9a6ac749896e044fe3122bd98e44ac9b>`         Controls how the padding is calculated                                              string       ``None`` (default), ``SAME_UPPER`` , ``SAME_LOWER`` , ``VALID``        Optional               
:ref:`output_padding <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a16e84dbe0f1d0f82b74ebd187a0fe466>`   Adds additional amount of padding per each spatial axis in ``dst`` .                s64          A s64 list containing non-negative values, all zeros by default        Optional               
:ref:`groups <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a1471e4e05a4db95d353cc867fe317314>`           Controls how input channels and output channels are divided into                    s64          A positive s64 value, ``1`` by default                                 Optional               
:ref:`data_format <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a4abbd547d2eb3887fd8613bb8be33cc5>`      Controls how to interpret the shape of ``src`` and ``dst`` .                        string       ``NCX`` , ``NXC`` (default)                                            Optional               
:ref:`weights_format <doxid-classdnnl_1_1graph_1_1op_1ac7650c0c15849338f9c558f53ce82684a51c305464b90b1e5e4092ccfb5e904a7>`   Controls how to interpret the shape of ``weights``                                  string       ``IOX`` , ``XOI`` (default)                                            Optional               
===========================================================================================================================  ==================================================================================  ===========  =====================================================================  =====================

.. note:: 

   If ``auto_pad`` is set to ``VALID``, ``SAME_UPPER``, or ``SAME_LOWER``, the attributes ``pads_begin`` and ``pads_end`` are ignored. ``VALID`` means no padding. For ``SAME_UPPER`` and ``SAME_LOWER``, the total padding along each spatial axis is the dilated kernel size minus the stride, clamped to zero. Taking the height dimension as an example, without padding the height of ``dst`` is :math:`OH = SH \cdot (IH - 1) + DKH + output\_padding_h`, where :math:`IH` is the height of ``src``, :math:`SH` is the stride, and :math:`DKH = 1 + (KH - 1) \cdot DH` is the dilated kernel height. With :math:`PH_{total} = \max(0, DKH - SH)`, the output height is :math:`OH = IH \cdot SH + output\_padding_h + \min(0, DKH - SH)`. When :math:`DKH \ge SH`, this reduces to :math:`OH = IH \cdot SH + output\_padding_h`. The total padding is split between the beginning and the end as described in :ref:`Auto Padding <doxid-dev_guide_op_convolution_1dev_guide_op_convolution_auto_pad>` of Convolution.
   
   


Execution arguments
~~~~~~~~~~~~~~~~~~~

The inputs and outputs must be provided according to below index order when constructing an operation.

Inputs
------

======  ==============  =====================  
Index   Argument Name   Required or Optional   
======  ==============  =====================  
0       ``src``         Required               
1       ``weights``     Required               
2       ``bias``        Optional               
======  ==============  =====================

.. note:: 

   The shape of :math:`\weights` is :math:`(in\_channels / groups, out\_channels, spatial\_shape)` for ``IOX`` format or :math:`(spatial\_shape, out\_channels, in\_channels / groups)` for ``XOI`` format. Both :math:`in\_channels` and :math:`out\_channels` must be divisible by groups attribute.
   
   


Outputs
-------

======  ==============  =====================  
Index   Argument Name   Required or Optional   
======  ==============  =====================  
0       ``dst``         Required               
======  ==============  =====================

Supported data types
~~~~~~~~~~~~~~~~~~~~

ConvTranspose operation supports the following data type combinations.

=====  ========  =====  =====  
Src    Weights   Bias   Dst    
=====  ========  =====  =====  
f32    f32       f32    f32    
bf16   bf16      bf16   bf16   
f16    f16       f16    f16    
=====  ========  =====  =====

