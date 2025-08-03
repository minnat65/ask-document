from django.db import models
from django.db.models.signals import post_delete
from django.dispatch import receiver

class Document(models.Model):
    name = models.CharField(max_length=255)
    file = models.FileField(upload_to='documents/', max_length=1000)  # Stores in MEDIA_ROOT/documents/

    def __str__(self):
        return self.name

# Automatically delete the file after deleting the model
@receiver(post_delete, sender=Document)
def delete_file_on_document_delete(sender, instance, **kwargs):
    if instance.file:
        if instance.file.storage.exists(instance.file.name):
            instance.file.delete(save=False)