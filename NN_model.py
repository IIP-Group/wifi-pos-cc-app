import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

class EmbeddingModel(nn.Module):
    def __init__(self, input_dim=512):
        super(EmbeddingModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.bn1 = nn.BatchNorm1d(input_dim)

        self.fc2 = nn.Linear(input_dim, 512)
        self.bn2 = nn.BatchNorm1d(512)

        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc4 = nn.Linear(256, 128)
        self.bn4 = nn.BatchNorm1d(128)

        self.fc5 = nn.Linear(128, 64)
        self.bn5 = nn.BatchNorm1d(64)

        self.fc6 = nn.Linear(64, 2)  # Output layer

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        x = F.relu(self.bn4(self.fc4(x)))
        x = F.relu(self.bn5(self.fc5(x)))
        x = self.fc6(x)  # Linear activation for output
        return x
    
class TripletNetwork(nn.Module):
    def __init__(self, input_dim, learning_rate=1e-4, triplet_margin=1.0):
        super(TripletNetwork, self).__init__()
        self.embedding_model = EmbeddingModel(input_dim)
        self.triplet_margin = float(triplet_margin)
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)  # Define optimizer
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            threshold=1e-3,
            threshold_mode='rel',
            min_lr=1e-6,
        )

    def forward(self, input_ref, input_close, input_far):
        embedding_ref = self.embedding_model(input_ref)
        embedding_close = self.embedding_model(input_close)
        embedding_far = self.embedding_model(input_far)
        
        # Concatenate along dimension 1 (features dimension)
        output = torch.cat([embedding_ref, embedding_close, embedding_far], dim=1)
        return output
    
    def triplet_loss(self, y_pred):        
        # Split the predictions into reference, close, and far embeddings
        ref = y_pred[:,:2]
        close = y_pred[:,2:4]
        far = y_pred[:,4:]

        # Compute squared Euclidean distances
        close_dist = torch.mean((ref - close) ** 2, dim=1)
        far_dist = torch.mean((ref - far) ** 2, dim=1)

        loss = torch.clamp(
            close_dist - far_dist + self.triplet_margin, min=0.0
        )
        return loss.mean()  # Return batch mean loss
    
    def _compute_instantaneous_speed_loss(
        self,
        emb_ref,
        ref_pnext,
        ref_idx,
        ref_pnext_idx,
        timestamps_t,
        phys_plausible_speed_m_s,
    ):
        """Velocity limit loss: penalize embedding speeds between reference sample and its +p neighbor above the speed limit."""
        emb_ref_pnext = self.embedding_model(ref_pnext)
        idx_ref = ref_idx.to(emb_ref.device)
        idx_ref_pnext = ref_pnext_idx.to(emb_ref.device)
        dt_pnext = torch.abs(timestamps_t[idx_ref] - timestamps_t[idx_ref_pnext])
        dist_pnext = torch.linalg.norm(emb_ref - emb_ref_pnext, dim=-1)
        valid_pnext = dt_pnext > 0
        if not valid_pnext.any():
            return None
        instantaneous_speed = dist_pnext[valid_pnext] / dt_pnext[valid_pnext]
        return F.relu(instantaneous_speed - phys_plausible_speed_m_s).mean()

    def _compute_anc_mse_loss(
        self,
        ref_predictions,
        ref_idx,
        pos_anc_points_t,
        anc_idcs_t,
    ):
        if pos_anc_points_t is None or anc_idcs_t is None or anc_idcs_t.numel() == 0:
            return None
        idx_ref = ref_idx.to(ref_predictions.device)
        batch_mask = torch.isin(idx_ref, anc_idcs_t)
        if not batch_mask.any():
            return None
        pos_batch = pos_anc_points_t[idx_ref]
        return torch.mean(
            torch.linalg.norm(ref_predictions[batch_mask] - pos_batch[batch_mask], 2, dim=-1) ** 2
        )
    
    def _compute_inbetween_anchor_area_loss(
        self,
        ref_predictions,
        ref_idx,
        assoc_center_t,
        assoc_center_radius_t,
        assoc_center_valid_idcs_t,
        epsilon=0.1,
    ):
        """In-between anchor-area loss: penalize embeddings outside the circle (assoc_center, radius + epsilon)."""
        if assoc_center_t is None or assoc_center_valid_idcs_t is None or assoc_center_valid_idcs_t.numel() == 0:
            return None
        idx_ref = ref_idx.to(ref_predictions.device)
        batch_mask = torch.isin(idx_ref, assoc_center_valid_idcs_t)
        if not batch_mask.any():
            return None
        assoc_center_batch = assoc_center_t[idx_ref]
        radius_batch = assoc_center_radius_t[idx_ref]

        return F.relu(
            torch.linalg.norm(ref_predictions[batch_mask] - assoc_center_batch[batch_mask], 2, dim=-1)
            - (radius_batch[batch_mask] + epsilon)
        ).mean()

    def train_model(
        self,
        device,
        dataset,
        epochs=10,
        batch_size=32,
        phys_plausible_speed_m_s=1.5,
        speed_constraint_inst=False,
        inbetween_anchor_area_constraint=False,
        inbetween_anchor_area_epsilon=0.1,
        loss_weight_triplet=1.0,
        loss_weight_inst_speed=1.0,
        loss_weight_anc_mse=1.0,
        loss_weight_inbetween_anchor=1.0,
        on_epoch_end=None,
    ):
        """Train the model using triplets and anchor geometry from ``dataset``.

        ``phys_plausible_speed_m_s`` is the allowed instantaneous embedding speed (m/s) for the
        reference-neighbor speed loss when ``speed_constraint_inst`` is enabled.
        """
        self.to(device)  # Move model to GPU if available
        train_loader = DataLoader(dataset=dataset.triplets, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(dataset=dataset.val_triplets, batch_size=batch_size, shuffle=False, drop_last=False)
        # Pre-convert anchor targets/indices once so shared MSE helper can be reused in train/validation without per-batch conversions.
        pos_anc_points = getattr(dataset, "pos_anc_points", None)
        pos_anc_points_t = (
            torch.as_tensor(np.asarray(pos_anc_points), dtype=torch.float32, device=device)
            if pos_anc_points is not None
            else None
        )
        anc_idcs = getattr(dataset, "anc_idcs", None)
        anc_idcs_t = (
            torch.as_tensor(np.asarray(anc_idcs), dtype=torch.long, device=device)
            if anc_idcs is not None and len(anc_idcs) > 0
            else None
        )
        pos_anc_points_validation_t = None
        if getattr(dataset, "pos_anc_points_validation", None) is not None:
            pos_anc_points_validation_t = torch.as_tensor(
                np.asarray(dataset.pos_anc_points_validation), dtype=torch.float32, device=device
            )
        anc_idcs_validation = getattr(dataset, "anc_idcs_validation", None)
        anc_idcs_validation_t = (
            torch.as_tensor(np.asarray(anc_idcs_validation), dtype=torch.long, device=device)
            if anc_idcs_validation is not None
            else None
        )
        assoc_center_t = None
        assoc_center_radius_t = None
        assoc_center_valid_idcs_t = None
        if getattr(dataset, "assoc_center_train", None) is not None:
            assoc_center_t = torch.as_tensor(
                np.asarray(dataset.assoc_center_train), dtype=torch.float32, device=device
            )
        if getattr(dataset, "assoc_center_radius_train", None) is not None:
            assoc_center_radius_t = torch.as_tensor(
                np.asarray(dataset.assoc_center_radius_train), dtype=torch.float32, device=device
            )
        assoc_center_valid_idcs = getattr(dataset, "assoc_center_valid_idcs_train", None)
        if assoc_center_valid_idcs is not None:
            assoc_center_valid_idcs_t = torch.as_tensor(
                np.asarray(assoc_center_valid_idcs), dtype=torch.long, device=device
            )
        assoc_center_validation_t = None
        assoc_center_radius_validation_t = None
        assoc_center_valid_idcs_validation_t = None
        if getattr(dataset, "assoc_center_validation", None) is not None:
            assoc_center_validation_t = torch.as_tensor(
                np.asarray(dataset.assoc_center_validation), dtype=torch.float32, device=device
            )
        if getattr(dataset, "assoc_center_radius_validation", None) is not None:
            assoc_center_radius_validation_t = torch.as_tensor(
                np.asarray(dataset.assoc_center_radius_validation), dtype=torch.float32, device=device
            )
        assoc_center_valid_idcs_validation = getattr(dataset, "assoc_center_valid_idcs_validation", None)
        if assoc_center_valid_idcs_validation is not None:
            assoc_center_valid_idcs_validation_t = torch.as_tensor(
                np.asarray(assoc_center_valid_idcs_validation), dtype=torch.long, device=device
            )
        # Keep timestamps in float64 to preserve small deltas for speed constraints.
        timestamps_t = torch.as_tensor(np.asarray(dataset.timestamps_train), dtype=torch.float64, device=device)
        timestamps_validation_t = torch.as_tensor(np.asarray(dataset.timestamps_validation), dtype=torch.float64, device=device)

        if anc_idcs is not None and len(anc_idcs) > 0:
            print(f"Semi-supervised learning: number of anchor-vicinity samples: {len(anc_idcs)}\n")
        print(f"\nBatch Size: {batch_size}\nEpochs: {epochs}\nLearning Rate: {self.optimizer.param_groups[0]['lr']}")
        if speed_constraint_inst:
            print(f"Speed constraint around reference sample (instantaneous speed) enabled: speed limit {phys_plausible_speed_m_s} m/s")
        if inbetween_anchor_area_constraint:
            print(f"Inbetween anchor area constraint enabled (epsilon={inbetween_anchor_area_epsilon:g}).")
        
        loss_per_epoch = torch.zeros(epochs, device=device)
        val_loss_per_epoch = torch.zeros(epochs, device=device)
        for epoch in range(epochs):
            total_loss = 0.0  # Visualize a total loss per epoch
            total_inst_speed_loss = 0.0 # Visualize a total instantaneous speed loss per epoch
            inst_speed_batches = 0 # Needed for calculating the average instantaneous speed loss per epoch
            self.train()  # Set model to training mode
            
            for batch_idx, (ref, close, far, ref_pnext, ref_idx, ref_pnext_idx) in enumerate(train_loader):
                ref, close, far = ref.to(device), close.to(device), far.to(device)
                ref_pnext = ref_pnext.to(device)
                
                # Forward pass
                self.optimizer.zero_grad()
                # The embedding model performs three forward passes, one for each triplet element
                output = self(ref, close, far)

                # Compute triplet loss
                loss = loss_weight_triplet * self.triplet_loss(output)

                # Penalize embedding separation beyond plausible motion for |delta_t| (velocity limit loss)
                if speed_constraint_inst:
                    emb_ref = output[:, :2]
                    inst_speed_loss = self._compute_instantaneous_speed_loss(
                        emb_ref,
                        ref_pnext,
                        ref_idx,
                        ref_pnext_idx,
                        timestamps_t,
                        phys_plausible_speed_m_s,
                    )
                    if inst_speed_loss is not None:
                        loss = loss + loss_weight_inst_speed * inst_speed_loss
                        total_inst_speed_loss += inst_speed_loss.item()
                        inst_speed_batches += 1

                loss_mse = self._compute_anc_mse_loss(
                    output[:, :2], ref_idx, pos_anc_points_t, anc_idcs_t
                )
                if loss_mse is not None:
                    loss = loss + loss_weight_anc_mse * loss_mse
                # Inbetween anchor area constraint
                if inbetween_anchor_area_constraint:
                    loss_inbetween_anchors = self._compute_inbetween_anchor_area_loss(
                        output[:, :2],
                        ref_idx,
                        assoc_center_t,
                        assoc_center_radius_t,
                        assoc_center_valid_idcs_t,
                        epsilon=inbetween_anchor_area_epsilon,
                    )
                    if loss_inbetween_anchors is not None:
                        loss = loss + loss_weight_inbetween_anchor * loss_inbetween_anchors
                
                total_loss += loss.item() # Visualize a total loss per epoch
                
                # Backpropagate the loss to get the gradients
                loss.backward()
                # Update the model parameters
                self.optimizer.step()
            
            avg_loss = total_loss / len(train_loader)
            avg_inst_speed_loss = (
                total_inst_speed_loss / inst_speed_batches if inst_speed_batches > 0 else 0.0
            )
            self.eval()
            val_total_loss = 0.0
            val_total_inst_speed_loss = 0.0
            val_inst_speed_batches = 0
            with torch.no_grad():
                for ref_v, close_v, far_v, ref_pnext_v, ref_idx_v, ref_pnext_idx_v in val_loader:
                    ref_v = ref_v.to(device)
                    close_v = close_v.to(device)
                    far_v = far_v.to(device)
                    ref_pnext_v = ref_pnext_v.to(device)
                    val_output = self(ref_v, close_v, far_v)
                    val_loss = loss_weight_triplet * self.triplet_loss(val_output)

                    if speed_constraint_inst:
                        emb_ref_v = val_output[:, :2]
                        inst_speed_loss_v = self._compute_instantaneous_speed_loss(
                            emb_ref_v,
                            ref_pnext_v,
                            ref_idx_v,
                            ref_pnext_idx_v,
                            timestamps_validation_t,
                            phys_plausible_speed_m_s,
                        )
                        if inst_speed_loss_v is not None:
                            val_loss = val_loss + loss_weight_inst_speed * inst_speed_loss_v
                            val_total_inst_speed_loss += inst_speed_loss_v.item()
                            val_inst_speed_batches += 1
                    val_loss_mse = self._compute_anc_mse_loss(
                        val_output[:, :2],
                        ref_idx_v,
                        pos_anc_points_validation_t,
                        anc_idcs_validation_t,
                    )
                    if val_loss_mse is not None:
                        val_loss = val_loss + loss_weight_anc_mse * val_loss_mse
                    if inbetween_anchor_area_constraint:
                        val_loss_inbetween_anchors = self._compute_inbetween_anchor_area_loss(
                            val_output[:, :2],
                            ref_idx_v,
                            assoc_center_validation_t,
                            assoc_center_radius_validation_t,
                            assoc_center_valid_idcs_validation_t,
                            epsilon=inbetween_anchor_area_epsilon,
                        )
                        if val_loss_inbetween_anchors is not None:
                            val_loss = val_loss + loss_weight_inbetween_anchor * val_loss_inbetween_anchors
                    val_total_loss += val_loss.item()
            avg_val_loss = val_total_loss / len(val_loader)
            self.scheduler.step(avg_val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss}\n"
                f"Instantaneous Speed Loss: {avg_inst_speed_loss}\n"
                f"Validation Loss: {avg_val_loss}\n"
                f"LR: {current_lr:.6g}"
            )
            loss_per_epoch[epoch] = avg_loss
            val_loss_per_epoch[epoch] = avg_val_loss
            if on_epoch_end is not None:
                on_epoch_end(epoch, self)
        return loss_per_epoch, val_loss_per_epoch

    def predict(self, device, test_data, batch_size=32, verbose=True):
        self.eval()
        test_loader = DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False)
        test_outputs = []
        with torch.no_grad():
            for batch in test_loader:
                test_batch = batch[0].to(device)
                # The embedding model only performs one forward pass
                output = self.embedding_model(test_batch)
                test_outputs.append(output)
        
        test_outputs = torch.cat(test_outputs, dim=0)
        if verbose:
            print("Test output shape:", test_outputs.shape)
        return test_outputs.cpu().detach().numpy()
