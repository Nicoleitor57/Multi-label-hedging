"""Programación del LR y parada temprana del entrenamiento conjunto.

'plateau' actúa por época: tras `patience` épocas seguidas sin mejorar la val, multiplica el LR de
todos los grupos por `factor`. No necesita conocer el horizonte, que con parada temprana no se sabe
de antemano.

No se usa torch.optim.lr_scheduler.ReduceLROnPlateau porque allí `patience=1` baja recién tras dos
épocas malas y la mejora es relativa (threshold 1e-4), distinto de la parada temprana y del guardado
del checkpoint. Aquí mejora = estrictamente mayor, y N épocas sin mejorar = actuar.

La meseta y la parada usan la misma métrica que elige el checkpoint (val e2e strict), así que el
checkpoint evaluado en test sigue siendo el mejor de las épocas corridas.
"""

class PlateauLR:
    """Baja el LR de todos los grupos ×`factor` tras `patience` épocas seguidas sin mejorar.

    `step(metric)` se llama una vez por época, después de evaluar val (mayor es mejor).
    Mejora = estrictamente mayor que el mejor visto, igual que el guardado del checkpoint.
    Tras bajar, el contador vuelve a 0: con patience=1 cada época sin mejora baja el LR.
    """

    def __init__(self, optimizer, factor=0.5, patience=1):
        if not 0.0 < factor < 1.0:
            raise ValueError(f'factor debe estar en (0,1), llegó {factor}')
        if patience < 1:
            raise ValueError(f'patience debe ser >= 1, llegó {patience}')
        self.optimizer, self.factor, self.patience = optimizer, factor, patience
        self.best, self.bad, self.n_reductions = None, 0, 0

    def step(self, metric):
        """-> True si en esta llamada bajó el LR."""
        if self.best is None or metric > self.best:
            self.best, self.bad = metric, 0
            return False
        self.bad += 1
        if self.bad < self.patience:
            return False
        for g in self.optimizer.param_groups:
            g['lr'] *= self.factor
        self.bad = 0
        self.n_reductions += 1
        return True


def should_stop(epochs_done, best_epoch, patience, min_epochs):
    """True si hay que cortar después de la época `epochs_done` (1-indexada).

    Corta cuando van `patience` épocas seguidas sin mejorar el mejor val, y nunca antes de
    completar `min_epochs`. patience <= 0 = apagado.
    """
    if patience <= 0:
        return False
    return epochs_done >= min_epochs and (epochs_done - best_epoch) >= patience
