using Microsoft.ML.Data;

namespace YMH219_ImageClassifier;

/// <summary>Modele giren veri: görüntü yolu ve etiket (klasör adı).</summary>
public class ImageData
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label { get; set; } = string.Empty;
}

/// <summary>Modelden çıkan veri: tahmin edilen etiket ve her sınıfın olasılığı.</summary>
public class ImagePrediction
{
    [ColumnName("Score")]
    public float[] Score { get; set; } = Array.Empty<float>();

    [ColumnName("PredictedLabelText")]
    public string PredictedLabelText { get; set; } = string.Empty;
}