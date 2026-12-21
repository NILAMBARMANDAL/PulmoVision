class PulmoVisionException(Exception):
    """Base exception for PulmoVision."""
    pass


class ConfigurationError(PulmoVisionException):
    """Configuration loading or validation failed."""
    pass


class DataIngestionError(PulmoVisionException):
    """Dataset loading failed."""
    pass


class DataValidationError(PulmoVisionException):
    """Dataset validation failed."""
    pass


class DataTransformationError(PulmoVisionException):
    """Image preprocessing failed."""
    pass


class ModelTrainingError(PulmoVisionException):
    """Model training failed."""
    pass


class ModelEvaluationError(PulmoVisionException):
    """Model evaluation failed."""
    pass


class ModelDeploymentError(PulmoVisionException):
    """Model deployment failed."""
    pass